# passk/eval/grid_cli.py
"""Non-Modal vLLM decoding-grid eval entrypoint for the AWS eval box (Phase-2 WIP file 4).

Mirrors env/modal_eval.py::grid_evaluate but as a plain CLI (`python -m passk.eval.grid_cli`)
driven by infra/sky/eval.yaml on an L4 box. Builds a vLLM-backed `sample_fn` and drives the
already-built, fully-tested passk.eval.grid.run_grid -- so the surface logic is shared, not
re-implemented.

GPU-only: vllm/math_verify are LAZY-imported inside main() so this module imports (and its
pure `build_grid_problems` helper is unit-testable) on a CPU box with no GPU stack.
"""
from __future__ import annotations

import argparse
import json

# pass@k slices to materialize. run_grid filters to k <= n, which is one off: at n=128 that
# emits pass@128. Use eval_ks(n) rather than this tuple directly.
EVAL_KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)

# The prompt protocol every committed surface was produced under: the tokenizer's own chat
# template, applied and inherited from the model; no explicit system message; no stop_token_ids.
# Changing any of these produces surfaces that are NOT comparable to the published ones.
DEFAULT_CHAT_TEMPLATE = "auto"


def eval_ks(n: int) -> tuple[int, ...]:
    """pass@k columns to materialize at sample size n: strictly k < n.

    At k == n, pass@k degenerates to the coverage indicator 1{c > 0} -- a count with no variance
    reduction, not an estimate -- which docs/STATUS.md forbids reporting and figures.py refuses
    to plot. `run_grid` filters to k <= n, so at n=128 the forbidden pass@128 column was written
    and was available to be selected on.

    No committed selection was ever made on such a column: `prereg.repeated_prereg` defaults
    `criterion_k=64`, its docstring already warns against `criterion_k == n`, and
    `report_surfaces.py` passes 64 explicitly. The defect was availability, not use. Filtering
    here removes the availability, and costs nothing downstream because every analysis
    recomputes from raw (n, c) rather than reading materialized columns (ADR-0011).
    """
    return tuple(k for k in EVAL_KS if k < n)


def protocol_suffix(chat_template: str = DEFAULT_CHAT_TEMPLATE, system: str | None = None,
                    stop_token_ids=()) -> str:
    """Label marker for a run whose prompt protocol is NOT the committed default.

    A surface produced under a different template, system message or stop set is not comparable
    to the published ones, so it must not be able to masquerade as one. The marker lands in the
    surface's `model` column -- the key every downstream comparison joins on -- which makes the
    two kinds of run impossible to confuse even if the filenames are careless. Empty string for
    a default run, so committed reruns keep byte-identical labels.
    """
    parts = []
    if chat_template != DEFAULT_CHAT_TEMPLATE:
        parts.append(f"ct-{chat_template}")
    if system is not None:
        parts.append("sys")
    if stop_token_ids:
        parts.append("stop" + "-".join(str(t) for t in stop_token_ids))
    return "_" + "_".join(parts) if parts else ""


def render_prompts(tok, problems: list[dict], append_instruction: bool,
                   chat_template: str, system: str | None) -> list[str]:
    """Prompt rendering for NON-default protocols only.

    The default path deliberately does not come through here -- main() calls
    `run_eval.build_prompts` exactly as before, so a committed rerun executes the identical code
    and cannot drift. This function exists to make the template explicit and identical across
    arms when that is what is wanted, rather than inherited per-model.

    Why that matters (finding 2026-08-13, `crossmodel`): Qwen2.5-Math tokenizers ship a chat
    template whose system slot already says "put your final answer within \\boxed{}", so under
    the default protocol the abel and bare arms were never instruction-free -- every arm carried
    the instruction, and the format contrast varied the scaffold and a second copy, not
    instructed-vs-not. `--chat-template none` renders the JSONL prompt as raw completion text;
    `--system` sets the message explicitly instead of inheriting whatever the model ships.
    """
    from passk.eval.run_eval import INSTRUCTION

    out = []
    for p in problems:
        content = f"{p['problem']} {INSTRUCTION}" if append_instruction else p["problem"]
        if chat_template == "none":
            out.append(content)
            continue
        msgs = ([{"role": "system", "content": system}] if system is not None else [])
        msgs.append({"role": "user", "content": content})
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def build_grid_problems(problems: list[dict], prompt_strs: list[str]) -> list[dict]:
    """Pair raw problems with their chat-templated prompt strings for run_grid.

    run_grid treats each p["problem"] as the FINAL prompt and does not re-wrap it, so the
    templated string must occupy "problem"; id/answer are carried through for scoring. Pure
    (no vllm) -> unit-testable offline, which is the whole point of factoring it out.
    """
    return [{"id": p["id"], "problem": tp, "answer": p["answer"]}
            for p, tp in zip(problems, prompt_strs)]


def main(argv=None):
    ap = argparse.ArgumentParser(description="vLLM decoding-grid pass@k eval -> surface parquet.")
    ap.add_argument("--model", required=True, help="HF id (base) or local checkpoint dir")
    ap.add_argument("--label", required=True, help="model column value, e.g. base | c0_s1")
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--no-instruction", action="store_true",
                    help="render p['problem'] as-is (it already carries the abel instruction); do NOT "
                         "append the default \\boxed{} instruction. Required when the JSONL holds the "
                         "exact training prompt so eval matches training (design audit D3).")
    ap.add_argument("--temps", default="",
                    help="comma-separated temperatures to sweep (top_p=1.0, min_p=0.0 each). Empty = "
                         "the full default grid. A single value (e.g. 1.0) is the fast first-look pass.")
    a = ap.parse_args(argv)

    # lazy GPU-only imports (kept out of module scope so the helper above stays CPU-testable)
    from vllm import LLM, SamplingParams
    from passk.eval.grid import default_settings, run_grid
    from passk.eval.run_eval import build_prompts, load_problems

    problems = load_problems(a.jsonl, a.limit)
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len, seed=0, trust_remote_code=True)
    grid_problems = build_grid_problems(problems, build_prompts(llm, problems, append_instruction=not a.no_instruction))

    def sample_fn(prompts, setting, n):
        sp = SamplingParams(n=n, temperature=setting["temperature"], top_p=setting["top_p"],
                            min_p=setting["min_p"], max_tokens=a.max_tokens, seed=0)
        return [[c.text for c in o.outputs] for o in llm.generate(prompts, sp)]

    settings = ([{"temperature": float(t), "top_p": 1.0, "min_p": 0.0} for t in a.temps.split(",") if t.strip()]
                or default_settings())
    df = run_grid(a.label, grid_problems, sample_fn, settings=settings,
                  n=a.n, ks=EVAL_KS, out=a.out)
    summary = {"label": a.label, "rows": len(df), "out": a.out,
               "mean_pass@1_by_temp": df.groupby("temperature")["pass@1"].mean().round(4).to_dict()}
    print("GRID_EVAL_SUMMARY", json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
