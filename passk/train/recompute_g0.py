"""Independent recomputation of token entropy + KL-from-base for the G0 gate.

The point of G0 (ADR-0011 revision): verl's logged signals must be trustworthy. So
we recompute them from FIRST PRINCIPLES on the saved checkpoint + base model, with no
verl code in the loop, and cross-check against verl's logged scalars.

For each of a few problems we:
  1. sample n completions from the POLICY checkpoint,
  2. teacher-force (prompt+completion) through BOTH policy and base,
  3. over the response tokens compute, per position:
       - policy entropy   H = -sum_v softmax(z)·logsoftmax(z)        (full distribution)
       - exact KL          = sum_v softmax(zp)·(logsoftmax(zp) - logsoftmax(zb))
       - k3 estimator      = r - 1 - log r,  r = exp(logp_base - logp_policy) on the
                             SAMPLED token  (this is verl's low_var_kl / kl_loss_type;
                             used to cross-check verl's logged actor/kl_loss apples-to-apples)
  4. average over response tokens per completion, then over completions per problem.

Writes a per-problem Parquet with the canonical signal schema. token_entropy and
kl_from_base are the recomputed (exact) values; kl_k3 is the estimator column for the
verl cross-check; solve_rate/reward_mean use an inline GSM8K-style check (NO math_verify
— this runs on the verl/hydra image where antlr 4.13 is absent).

ANTLR/import note: imports only torch + transformers + pandas + passk.train.signal_logger
(pandas-only). Must never import passk.eval.verify (that pulls math_verify).

    python -m passk.train.recompute_g0 \
        --ckpt /models/tracer/global_step_1/actor/huggingface \
        --base Qwen/Qwen2.5-Math-1.5B \
        --prompts /data/tracer_train.parquet \
        --step 1 --limit 5 --n 4 \
        --out /models/tracer/g0_recompute.parquet
"""
from __future__ import annotations

import argparse
import math
import re

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from passk.train.signal_logger import REQUIRED_COLUMNS, write_parquet

INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."


def _last_boxed_or_number(text: str) -> str | None:
    """Extract the final answer: last \\boxed{...} content, else last integer-ish token."""
    m = list(re.finditer(r"\\boxed\{([^{}]*)\}", text))
    if m:
        return m[-1].group(1).strip()
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


def _gsm8k_correct(completion: str, gold: str) -> bool:
    """Inline GSM8K-style correctness (no math_verify): compare final number to gold."""
    pred = _last_boxed_or_number(completion)
    if pred is None:
        return False
    pred = pred.replace(",", "").rstrip(".")
    gold = str(gold).replace(",", "").strip()
    if pred == gold:
        return True
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


def _build_prompt(tok, question: str) -> str:
    content = f"{question} {INSTRUCTION}"
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
    return content


@torch.no_grad()
def _per_token_signals(policy, base, input_ids, prompt_len):
    """Return (mean_entropy, mean_exact_kl, mean_k3) over response tokens of one sequence."""
    device = next(policy.parameters()).device
    ids = input_ids.to(device).unsqueeze(0)
    zp = policy(ids).logits[0]  # [T, V]
    zb = base(ids).logits[0]
    # predictions for position t live at logits[t-1]; response tokens are prompt_len..T-1
    lo, hi = prompt_len - 1, ids.shape[1] - 1
    if hi <= lo:
        return float("nan"), float("nan"), float("nan")
    zp, zb = zp[lo:hi], zb[lo:hi]                  # logits predicting each response token
    tgt = ids[0, prompt_len:]                      # the realized response tokens
    lpp = torch.log_softmax(zp, dim=-1)
    lpb = torch.log_softmax(zb, dim=-1)
    pp = lpp.exp()
    entropy = (-(pp * lpp).sum(-1)).mean().item()                       # full-dist entropy
    exact_kl = (pp * (lpp - lpb)).sum(-1).mean().item()                 # exact KL(policy||base)
    # k3 on sampled tokens: r = exp(logp_base - logp_policy); k3 = r - 1 - log r
    lp_tok = lpp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    lb_tok = lpb.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    logr = lb_tok - lp_tok
    r = logr.exp()
    k3 = (r - 1 - logr).mean().item()
    return entropy, exact_kl, k3


def recompute(ckpt, base_id, prompts_path, step, limit, n, out, temperature=1.0, max_new_tokens=512):
    df = pd.read_parquet(prompts_path).head(limit)
    tok = AutoTokenizer.from_pretrained(ckpt)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    policy = AutoModelForCausalLM.from_pretrained(ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
    base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()

    rows = []
    for _, ex in df.iterrows():
        info = ex["extra_info"]
        pid, gold = info["id"], str(info["answer"])
        question = info["question"]
        prompt = _build_prompt(tok, question)
        enc = tok(prompt, return_tensors="pt").to("cuda")
        prompt_len = enc.input_ids.shape[1]
        gen = policy.generate(
            **enc, do_sample=True, temperature=temperature, top_p=1.0,
            num_return_sequences=n, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
        )
        ents, kls, k3s, correct = [], [], [], 0
        for seq in gen:
            e, kl, k3 = _per_token_signals(policy, base, seq, prompt_len)
            if not math.isnan(e):
                ents.append(e); kls.append(kl); k3s.append(k3)
            completion = tok.decode(seq[prompt_len:], skip_special_tokens=True)
            correct += int(_gsm8k_correct(completion, gold))
        rows.append({
            "step": step,
            "problem_id": pid,
            "seed": 0,
            "condition": "tracer",
            "token_entropy": sum(ents) / len(ents) if ents else float("nan"),
            "kl_from_base": sum(kls) / len(kls) if kls else float("nan"),
            "kl_k3": sum(k3s) / len(k3s) if k3s else float("nan"),
            "reward_mean": correct / n,
            "solve_rate": correct / n,
        })
        print(f"{pid}: entropy={rows[-1]['token_entropy']:.4f} "
              f"kl_exact={rows[-1]['kl_from_base']:.4f} kl_k3={rows[-1]['kl_k3']:.4f} "
              f"solve={rows[-1]['solve_rate']:.2f}")

    out_df = pd.DataFrame(rows)
    write_parquet(out_df, out)  # validates REQUIRED_COLUMNS
    summary = {
        "n_problems": len(out_df),
        "mean_token_entropy": round(out_df["token_entropy"].mean(), 4),
        "mean_kl_from_base": round(out_df["kl_from_base"].mean(), 4),
        "mean_kl_k3": round(out_df["kl_k3"].mean(), 4),
        "mean_solve_rate": round(out_df["solve_rate"].mean(), 3),
        "out": out,
    }
    print("RECOMPUTE_SUMMARY", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="policy checkpoint HF dir")
    ap.add_argument("--base", default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--prompts", required=True, help="tracer parquet (for problems+ids)")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recompute(a.ckpt, a.base, a.prompts, a.step, a.limit, a.n, a.out, a.temperature, a.max_new_tokens)


if __name__ == "__main__":
    main()
