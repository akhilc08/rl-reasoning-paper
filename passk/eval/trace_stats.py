"""Does the base model's \\boxed{} gain come from better reasoning, or from a scorer that could
not read the answer it already had?

docs/STATUS.md reports +24.21 pp of base pass@1 on MATH-500 from nothing but a \\boxed{}
instruction and INTERPRETS it as the strict scorer failing to read correct reasoning. That is
an inference; scripts/aws_format_traces.sh exists to measure it. This module is the consumer:
it reads the `traces_*.parquet` written by passk.eval.dump_traces and computes, per arm, how
often a completion states no answer the strict scorer can parse at all.

Every quantity here is measured from the traces themselves. STATUS.md's numbers are under
audit revision and are quoted only as the claim under test, never used as an input -- the
accounting below divides by the accuracy gain THESE traces show, not by 24.21.

The measurement is made with the REAL scorer -- passk.eval.verify.parse_failed, the same strict
LaTeX/\\boxed{} extraction the pass@k numbers are built on -- recomputed from the trace text
rather than trusted from the stored column, so a scorer change since the dump shows up as a
disagreement instead of a silently stale number.

The campaign predicts base/abel HIGH and the other three arms LOW. That prediction is stated as
three signed contrasts with confidence intervals, so `verdict` can come back REJECTED: if base
parse-failure is similar in both formats, the +24.21 pp is real reasoning improvement and the
scorer-artifact framing in STATUS.md is wrong. Nothing here is written to favour the prediction.

    python -m passk.eval.trace_stats --s3 s3://passk-checkpoints/traces/
    python -m passk.eval.trace_stats --dir /tmp/traces --out-csv trace_stats.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from passk.analysis.surface import paired_bootstrap
from passk.eval.verify import parse_failed

TRACE_RE = re.compile(r"^traces_(?P<arm>.+)\.parquet$")
REQUIRED_COLUMNS = ("problem_id", "model", "gold", "trace", "answer_correct", "parse_failed")
# The four arms scripts/aws_format_traces.sh launches, and the prediction under test: the first
# arm is claimed to be the only one with a high parse-failure rate.
PREDICTED_HIGH = "base_abel"
PREDICTED_LOW = ("base_boxed", "s1_150_abel", "s1_150_boxed")


def _aws_bin() -> str:
    return os.environ.get("AWS_BIN") or shutil.which("aws") or str(Path(sys.prefix) / "bin" / "aws")


def sync_from_s3(uri: str, dest, quiet: bool = True) -> Path:
    """Read-only `aws s3 sync` of the trace parquets. Never writes to the bucket."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [_aws_bin(), "s3", "sync", uri.rstrip("/") + "/", str(dest),
           "--exclude", "*", "--include", "traces_*.parquet"]
    if quiet:
        cmd.append("--quiet")
    subprocess.run(cmd, check=True)
    return dest


def discover(directory) -> dict[str, Path]:
    """{arm: path} for every traces_<arm>.parquet in `directory`."""
    out = {}
    for p in sorted(Path(directory).glob("traces_*.parquet")):
        m = TRACE_RE.match(p.name)
        if m:
            out[m["arm"]] = p
    return out


def load_traces(path) -> pd.DataFrame:
    """Read one arm's trace parquet, checking it carries the dump_traces schema."""
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{Path(path).name} is missing columns {missing}; "
                         f"has {list(df.columns)}")
    return df


def lenient_correct(pred: str, gold: str) -> bool:
    """PERMISSIVE diagnostic: does math-verify's DEFAULT (anchor-free) extraction call it right?

    This is deliberately the configuration passk.eval.verify refuses to use for scoring -- it
    pulls a bare number out of arbitrary prose and would manufacture the answer-guessing
    artifact (verify.py, finding 2026-06-04). It is used here ONLY on completions the strict
    scorer could not parse, and only to ask a diagnostic question: of the answers the scorer
    could not read, how many were the right answer stated in prose? That converts the
    parse-failure rate from an upper bound on the format artifact into an estimate of it.

    It must never be used to score pass@k. A number derived from it is labelled `lenient`.

    Threading is handled by the same rule as the strict scorer, imported rather than
    re-implemented: this function calls math-verify directly, so it carried the identical
    signal.alarm defect (silently False for every input off the main thread) and the rule for
    when to disable the timeout must not be allowed to diverge between the two scorers.
    """
    from math_verify import parse, verify

    from passk.eval.verify import ScorerUnavailable, _environment_failure, _timeout_kwargs

    try:
        g = parse(r"\boxed{" + gold + "}", **_timeout_kwargs("parsing_timeout"))
        # default config == anchor-free expression extraction
        p = parse(pred, **_timeout_kwargs("parsing_timeout"))
        return bool(g and p and verify(g, p, **_timeout_kwargs("timeout_seconds")))
    except Exception as exc:
        if _environment_failure(exc):
            raise ScorerUnavailable(f"the permissive diagnostic could not run: {exc}") from exc
        return False


def score_arm(df: pd.DataFrame, recompute: bool = True, lenient: bool = True) -> pd.DataFrame:
    """Add `strict_parse_failed` (and, on those rows, `lenient_correct`).

    recompute=True re-runs verify.parse_failed over the trace text. The dump already stored the
    flag, but re-deriving it from the text is what makes this an independent measurement rather
    than a readback, and the disagreement count (see arm_stats) surfaces any scorer drift.
    """
    out = df.copy()
    out["strict_parse_failed"] = (out["trace"].map(parse_failed) if recompute
                                  else out["parse_failed"].astype(bool))
    if lenient:
        mask = out["strict_parse_failed"].values
        vals = np.zeros(len(out), dtype=bool)
        if mask.any():
            sub = out.loc[mask, ["trace", "gold"]]
            vals[mask] = [lenient_correct(t, g) for t, g in zip(sub["trace"], sub["gold"])]
        out["lenient_correct"] = vals
    return out


# --- the pre-registered mechanism decomposition (docs/mechanism-prereg.md) -------------
#
# Registered before base_abel, base_boxed or s1_150_abel existed. These thresholds are the
# pre-registration; changing them after seeing the arms would void it. Any post hoc analysis
# must be reported alongside the pre-registered verdict, labelled as post hoc.
DOMINANCE_SHARE = 0.60      # a mechanism must cover this much of the gain to be "predominant"
DOMINANCE_RATIO = 2.0       # ...and this many times the other mechanism
MIXED_FLOOR = 0.20          # both above this -> MIXED rather than one dominating
EXPLAINED_FLOOR = 0.50      # below this jointly -> UNEXPLAINED, both mechanisms are wrong
# corroborating-signature thresholds
DELIM_MIN_RECOVERABLE = 0.30
DELIM_MAX_TRUNC = 0.50
DELIM_MAX_LEN_RATIO = 1.25
LEN_MIN_TRUNC = 0.70
LEN_MAX_RECOVERABLE = 0.20
LEN_MIN_LEN_RATIO = 1.50
LEN_MIN_TERSENESS = 0.10    # readable completions at least 10% shorter in the boxed arm
# falsification thresholds
FALSIFY_DELIM_RECOVERABLE = 0.10
FALSIFY_LEN_TRUNC = 0.30
RL_DELTA_FRACTION = 0.5     # RL format gain above this fraction of the base's voids the contrast

# Bootstrap settings are pinned, not defaulted. `artifact` measured surface.paired_bootstrap at
# B=4000 carrying +-0.19 pp of Monte Carlo noise on interval endpoints -- ~19x the precision such
# intervals get printed to -- with no seed ever recorded. Pinned here so the verdict is
# reproducible bit for bit.
#
# Measured on this statistic at 500 problems x 8, heterogeneous, 8 seeds: the D and L POINT
# estimates are exactly seed-independent (they are deterministic functions of the data, with no
# bootstrap in them), so every dominance threshold above is applied to a quantity with zero Monte
# Carlo noise. Only the D-L interval endpoints move: spread 0.0061 at B=4000, 0.0036 at B=20000.
# DL_MC_MARGIN is set comfortably above that, so "the interval excludes zero" can never be an
# artifact of which resampling draw we happened to take.
MECHANISM_REPS = 20000
MECHANISM_SEED = 0
DL_MC_MARGIN = 0.01

TERMINAL_CHARS = (".", "!", "?", "$", "}", ")")


def truncation_shaped(trace: str) -> bool:
    """Completion cut off mid-sentence: non-empty and not ending in terminal punctuation.

    A PROXY, and labelled as one. The definitive statistic is vLLM's finish_reason, which
    dump_traces discards (`_vllm_sample_fn` keeps `c.text` and drops `c.finish_reason`, and the
    parquet has no such column). Adding it is a one-line producer change that would make this
    test an observation instead of an inference -- not made here, because changing the producer
    while its jobs are in flight would split the schema across arms.
    """
    t = (trace or "").rstrip()
    return bool(t) and not t.endswith(TERMINAL_CHARS)


def categorize(df: pd.DataFrame) -> pd.DataFrame:
    """Add the mutually exclusive failure categories R / T / O from the pre-registration.

    Precedence is fixed in the pre-registration: if a permissive scorer can read the right
    answer (R), the missing delimiter is what cost the point, whatever the completion's shape.
    R + T + O == the strict parse-failure rate, so the decomposition is additive.
    """
    out = df.copy()
    if "lenient_correct" not in out:
        raise ValueError("mechanism analysis needs the lenient diagnostic; score with lenient=True")
    failed = out["strict_parse_failed"].to_numpy(dtype=bool)
    lenient = out["lenient_correct"].to_numpy(dtype=bool)
    trunc = out["trace"].map(truncation_shaped).to_numpy(dtype=bool)
    out["cat_R"] = failed & lenient
    out["cat_T"] = failed & ~lenient & trunc
    out["cat_O"] = failed & ~lenient & ~trunc
    out["truncation_shaped"] = trunc
    return out


def _per_problem(df: pd.DataFrame, col: str) -> pd.Series:
    """Per-problem mean of a per-completion flag, indexed by problem_id and sorted.

    The bootstrap unit is the PROBLEM, not the completion: the n completions of one problem are
    not independent draws, so resampling completions would give intervals that are too narrow.
    """
    return df.groupby("problem_id")[col].mean().sort_index()


def arm_stats(df: pd.DataFrame, arm: str, reps: int = 4000, seed: int = 0) -> dict:
    """Parse-failure rate and accuracy for one arm, with problem-clustered bootstrap CIs."""
    pf = _per_problem(df, "strict_parse_failed")
    acc = _per_problem(df, "answer_correct")
    pf_mean, pf_lo, pf_hi = paired_bootstrap(pf.values, reps=reps, seed=seed)
    ac_mean, ac_lo, ac_hi = paired_bootstrap(acc.values, reps=reps, seed=seed)
    row = {
        "arm": arm,
        "problems": int(df["problem_id"].nunique()),
        "traces": int(len(df)),
        "parse_failure_rate": pf_mean, "pf_lo": pf_lo, "pf_hi": pf_hi,
        "accuracy": ac_mean, "acc_lo": ac_lo, "acc_hi": ac_hi,
        # a non-zero count means the stored flag and the current scorer disagree -> investigate
        # before quoting anything, because the pass@k surfaces used the scorer, not the column.
        "stored_flag_disagreements": int((df["strict_parse_failed"] != df["parse_failed"].astype(bool)).sum()),
    }
    if "lenient_correct" in df:
        # share of ALL completions that the strict scorer could not read but a permissive one
        # calls correct -- the part of the parse-failure rate that is actually a lost answer.
        row["lenient_recoverable_rate"] = float(_per_problem(df, "lenient_correct").mean())
    return row


def failure_profile(df: pd.DataFrame) -> dict:
    """What the unreadable completions actually look like -- descriptive, no invented label.

    A parse failure has two very different causes and the campaign's argument only works for one
    of them: the model stated its answer where the strict scorer cannot read it, versus the model
    never reached an answer because generation hit max_tokens mid-derivation. The first real arm
    to land (s1_150_boxed) was 10.65% unreadable, and those completions were TWICE the length of
    the readable ones and almost never contained the string `boxed` -- i.e. mostly the second
    cause, in an arm the prediction calls LOW.

    Rather than guess a truncation threshold, three facts are reported and the reader draws the
    line: whether the completion tried to box at all, whether a permissive scorer finds the right
    answer in it, and its length against the readable completions of the same arm.
    """
    pf = df[df["strict_parse_failed"]]
    readable = df[~df["strict_parse_failed"]]
    out = {"failures": int(len(pf)),
           "boxed_attempted": float(pf["trace"].str.contains("boxed").mean()) if len(pf) else 0.0,
           "median_chars": float(pf["trace"].str.len().median()) if len(pf) else 0.0,
           "median_chars_readable": float(readable["trace"].str.len().median()) if len(readable) else 0.0,
           # A completion that ran past the turn ender can carry a SECOND \\boxed{} -- from a
           # hallucinated follow-up turn, or just a restated answer -- and math-verify takes the
           # LAST one, so the completion is scored off whichever came last (`crossmodel`).
           #
           # Detected by counting \\boxed{}, NOT by looking for <|im_start|>/<|im_end|>. The
           # turn markers are stripped by vLLM's skip_special_tokens=True before the text is
           # stored -- verified, zero occurrences across 4000 real traces -- so a marker search
           # cannot return a hit on this schema whatever the model did. An earlier version of
           # this diagnostic searched for the markers and reported a 0.0% that could not have
           # been anything else.
           "multi_boxed_share": float((df["trace"].str.count(r"\\boxed\{") >= 2).mean()),
           # Qwen2.5-Math writes tool-integrated traces: a ```python block plus an ```output
           # block it hallucinates (`transfer` measured 51.5% of one arm). Truncation inside a
           # code block is a different animal from truncation inside prose, and this population
           # drives the median length, so the length proxy must be read next to it.
           "tir_share": float(df["trace"].str.contains("```python", regex=False).mean())}
    if "lenient_correct" in df:
        out["lenient_correct_share"] = float(pf["lenient_correct"].mean()) if len(pf) else 0.0
    return out


def contrast(a: pd.DataFrame, b: pd.DataFrame, col: str, reps: int = 4000, seed: int = 0) -> dict:
    """a - b on `col`, paired per problem over the problem_ids the two arms share.

    The format arms are the same 500 MATH problems in two prompt wrappers (verified: the abel
    and boxed JSONLs carry identical ids), so the contrast is paired and much tighter than two
    independent intervals. `full_overlap` is False when the arms do not cover exactly the same
    problems -- the contrast is still paired, but only over the intersection, and the two rates
    quoted per arm are then computed on different problem sets than the contrast.
    """
    pa, pb = _per_problem(a, col), _per_problem(b, col)
    ids = pa.index.intersection(pb.index)
    if len(ids) == 0:
        raise ValueError("arms share no problem_id; the contrast would be meaningless")
    d = pa.reindex(ids).values - pb.reindex(ids).values
    mean, lo, hi = paired_bootstrap(d, reps=reps, seed=seed)
    return {"delta": mean, "lo": lo, "hi": hi, "n_problems": int(len(ids)),
            "full_overlap": bool(len(pa) == len(pb) == len(ids)),
            "significant": bool(lo > 0 or hi < 0)}


def format_verdict(arms: dict[str, pd.DataFrame], reps: int = 4000, seed: int = 0) -> dict:
    """Test the campaign's prediction, and try to fail it.

    Prediction: base_abel's parse-failure rate is HIGH and the other three are LOW. Rendered as
    three signed contrasts (base_abel minus each other arm):

      HELD      every available contrast is positive with a CI excluding 0
      PARTIAL   some are, some are not -- the pattern is not the clean one predicted
      REJECTED  none is -- base_abel is not distinctively unreadable, so the +24.21 pp is not a
                parse artifact and the STATUS.md framing must be rewritten
      INCOMPLETE  base_abel, or every comparison arm, has not landed yet
    """
    if PREDICTED_HIGH not in arms:
        return {"verdict": "INCOMPLETE", "reason": f"{PREDICTED_HIGH} has not landed",
                "contrasts": {}}
    others = [a for a in PREDICTED_LOW if a in arms]
    if not others:
        return {"verdict": "INCOMPLETE", "reason": "no comparison arm has landed",
                "contrasts": {}}
    cs = {a: contrast(arms[PREDICTED_HIGH], arms[a], "strict_parse_failed", reps=reps, seed=seed)
          for a in others}
    holds = [c["delta"] > 0 and c["significant"] for c in cs.values()]
    verdict = ("HELD" if all(holds) else "REJECTED" if not any(holds) else "PARTIAL")
    out = {"verdict": verdict, "contrasts": cs,
           "missing_arms": [a for a in PREDICTED_LOW if a not in arms]}
    if out["missing_arms"] and verdict == "HELD":
        out["verdict"] = "HELD (so far)"
    return out


def accounting(arms: dict[str, pd.DataFrame], reps: int = 4000, seed: int = 0) -> dict | None:
    """Can the parse-failure drop account for the base model's \\boxed{} accuracy gain?

    Two quantities, both measured on these traces rather than taken from STATUS.md:

      upper_bound_share  = drop in parse-failure / gain in accuracy. Every unreadable completion
                           would have had to be correct for the artifact to explain this much;
                           it cannot explain more.
      lenient_share      = drop in (unreadable BUT actually right) / gain in accuracy. The
                           permissive-extraction estimate of how much really was a lost answer.

    A share near 1 supports the scorer-artifact reading; a share near 0 refutes it and the
    gain is reasoning. Shares are only defined when the accuracy gain is positive -- if the
    boxed arm is not more accurate here, the premise of the question has already failed.
    """
    if not {"base_abel", "base_boxed"} <= set(arms):
        return None
    a, b = arms["base_abel"], arms["base_boxed"]
    acc = contrast(b, a, "answer_correct", reps=reps, seed=seed)          # boxed - abel
    pf = contrast(a, b, "strict_parse_failed", reps=reps, seed=seed)      # abel - boxed
    out = {"accuracy_gain_pp": acc["delta"] * 100, "acc_lo_pp": acc["lo"] * 100,
           "acc_hi_pp": acc["hi"] * 100,
           "parse_failure_drop_pp": pf["delta"] * 100, "pf_lo_pp": pf["lo"] * 100,
           "pf_hi_pp": pf["hi"] * 100,
           "upper_bound_share": None, "lenient_share": None}
    if acc["delta"] > 0:
        out["upper_bound_share"] = pf["delta"] / acc["delta"]
        if "lenient_correct" in a and "lenient_correct" in b:
            rec = contrast(a, b, "lenient_correct", reps=reps, seed=seed)
            out["lenient_recoverable_drop_pp"] = rec["delta"] * 100
            out["lenient_share"] = rec["delta"] / acc["delta"]
    return out


def _arm_vectors(df: pd.DataFrame, ids) -> dict:
    """Per-problem aggregates for one arm, aligned to `ids`, ready for a clustered bootstrap."""
    g = df.groupby("problem_id")
    readable = ~df["strict_parse_failed"]
    num = df.assign(_x=(df["answer_correct"] & readable)).groupby("problem_id")["_x"].sum()
    den = df.assign(_x=readable).groupby("problem_id")["_x"].sum()
    return {
        "R": g["cat_R"].mean().reindex(ids).to_numpy(float),
        "T": g["cat_T"].mean().reindex(ids).to_numpy(float),
        "acc": g["answer_correct"].mean().reindex(ids).to_numpy(float),
        "rd_num": num.reindex(ids).to_numpy(float),
        "rd_den": den.reindex(ids).to_numpy(float),
    }


def _shares(abel: dict, boxed: dict, idx) -> tuple[float, float, float] | None:
    """(Dacc_pp, D, L) on one (re)sample of problems; None when the gain is not positive."""
    dacc = (boxed["acc"][idx].mean() - abel["acc"][idx].mean()) * 100.0
    if dacc <= 0:
        return None
    d_pp = (abel["R"][idx].mean() - boxed["R"][idx].mean()) * 100.0
    l_upper = (abel["T"][idx].mean() - boxed["T"][idx].mean()) * 100.0
    den = boxed["rd_den"][idx].sum()
    acc_readable = float(boxed["rd_num"][idx].sum() / den) if den else 0.0
    return dacc, d_pp / dacc, (l_upper * acc_readable) / dacc


def decompose(abel_df: pd.DataFrame, boxed_df: pd.DataFrame, reps: int = MECHANISM_REPS,
              seed: int = MECHANISM_SEED) -> dict:
    """The pre-registered decomposition of the base \\boxed{} gain into D and L.

    Both shares are ratios of quantities measured on the same problems, so the bootstrap
    resamples problems once and recomputes the whole pipeline, giving a well-defined interval
    on D - L. Resamples in which the accuracy gain is not positive are dropped and counted:
    a large `unstable_resamples` share is itself the finding, not a nuisance.
    """
    abel_df, boxed_df = categorize(abel_df), categorize(boxed_df)
    ids = sorted(set(abel_df["problem_id"]) & set(boxed_df["problem_id"]))
    if not ids:
        raise ValueError("base arms share no problem_id; the decomposition would be meaningless")
    a, b = _arm_vectors(abel_df, ids), _arm_vectors(boxed_df, ids)
    full = _shares(a, b, np.arange(len(ids)))
    out = {"n_problems": len(ids), "premise_holds": full is not None}
    if full is None:
        dacc = (b["acc"].mean() - a["acc"].mean()) * 100.0
        return {**out, "accuracy_gain_pp": dacc, "D": None, "L": None}
    dacc, D, L = full
    rng = np.random.default_rng(seed)
    diffs, dropped = [], 0
    for _ in range(reps):
        s = _shares(a, b, rng.integers(0, len(ids), len(ids)))
        if s is None:
            dropped += 1
        else:
            diffs.append(s[1] - s[2])
    lo, hi = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))) if diffs else (0.0, 0.0)
    return {**out, "accuracy_gain_pp": dacc, "D": D, "L": L,
            "d_minus_l": D - L, "dl_lo": lo, "dl_hi": hi,
            # excluding zero by more than the estimator's own Monte Carlo noise, not merely
            # excluding zero -- a threshold inside its estimator noise is not a threshold
            "dl_excludes_zero": bool(lo > DL_MC_MARGIN or hi < -DL_MC_MARGIN),
            "unstable_resamples": dropped / reps}


def signature_checks(abel_df: pd.DataFrame, boxed_df: pd.DataFrame) -> dict:
    """The corroborating signatures from the pre-registration, per mechanism."""
    a, b = categorize(abel_df), categorize(boxed_df)
    fa = a[a["strict_parse_failed"]]
    pf = len(fa) or 1
    r_share = float(a["cat_R"].sum() / pf)
    t_share = float(a["truncation_shaped"][a["strict_parse_failed"]].mean()) if len(fa) else 0.0
    med_fail = float(fa["trace"].str.len().median()) if len(fa) else 0.0
    med_read = float(a.loc[~a["strict_parse_failed"], "trace"].str.len().median() or 1)
    len_ratio = med_fail / med_read if med_read else 0.0
    read_a = a.loc[~a["strict_parse_failed"], "trace"].str.len().median() or 0.0
    read_b = b.loc[~b["strict_parse_failed"], "trace"].str.len().median() or 0.0
    terseness = float((read_a - read_b) / read_a) if read_a else 0.0
    delim = {"recoverable_share": r_share >= DELIM_MIN_RECOVERABLE,
             "truncation_share": t_share <= DELIM_MAX_TRUNC,
             "length_ratio": len_ratio <= DELIM_MAX_LEN_RATIO}
    length = {"truncation_share": t_share >= LEN_MIN_TRUNC,
              "recoverable_share": r_share <= LEN_MAX_RECOVERABLE,
              "length_ratio": len_ratio >= LEN_MIN_LEN_RATIO,
              "terseness": terseness >= LEN_MIN_TERSENESS}
    prof = failure_profile(a)
    return {"tir_share": prof["tir_share"], "multi_boxed_share": prof["multi_boxed_share"],
            "r_share_of_failures": r_share, "truncation_share_of_failures": t_share,
            "failure_median_chars": med_fail, "readable_median_chars": med_read,
            "length_ratio": len_ratio, "terseness": terseness,
            "delimiter": delim, "length": length,
            "delimiter_all_pass": all(delim.values()), "length_all_pass": all(length.values()),
            # falsification is about the mechanism itself, not which one wins
            "delimiter_falsified": r_share < FALSIFY_DELIM_RECOVERABLE,
            "length_falsified": t_share < FALSIFY_LEN_TRUNC and terseness <= 0}


def mechanism_verdict(dec: dict, sig: dict) -> dict:
    """Apply the pre-registered decision rule, in order. First matching clause wins."""
    if not dec["premise_holds"]:
        return {"verdict": "PREMISE FAILED",
                "why": "the boxed arm is not more accurate on these traces; there is no gain to "
                       "decompose and the quoted +24.21 pp does not reproduce at n=8"}
    D, L = dec["D"], dec["L"]
    if D + L < EXPLAINED_FLOOR:
        return {"verdict": "UNEXPLAINED",
                "why": f"D+L = {D + L:.2f} < {EXPLAINED_FLOOR}: neither mechanism accounts for "
                       "half the gain, so both the delimiter framing and the length story are wrong"}
    excludes = dec["dl_excludes_zero"]
    if D >= DOMINANCE_SHARE and D >= DOMINANCE_RATIO * L and excludes:
        v = {"verdict": "PREDOMINANTLY DELIMITER", "why": f"D={D:.2f}, L={L:.2f}"}
        return v if sig["delimiter_all_pass"] else {
            "verdict": "AMBIGUOUS",
            "why": f"D={D:.2f} clears the threshold but the delimiter signature checks disagree: "
                   f"{[k for k, ok in sig['delimiter'].items() if not ok]}"}
    if L >= DOMINANCE_SHARE and L >= DOMINANCE_RATIO * D and excludes:
        v = {"verdict": "PREDOMINANTLY LENGTH", "why": f"L={L:.2f}, D={D:.2f}"}
        return v if sig["length_all_pass"] else {
            "verdict": "AMBIGUOUS",
            "why": f"L={L:.2f} clears the threshold but the length signature checks disagree: "
                   f"{[k for k, ok in sig['length'].items() if not ok]}"}
    if D >= MIXED_FLOOR and L >= MIXED_FLOOR:
        return {"verdict": "MIXED", "why": f"both mechanisms present: D={D:.2f}, L={L:.2f}"}
    return {"verdict": "AMBIGUOUS",
            "why": f"D={D:.2f}, L={L:.2f}"
                   + ("" if excludes else "; the D-L interval covers 0, so the arms do not "
                                          "separate the mechanisms at this sample size")}


def rl_delta_check(arms: dict[str, pd.DataFrame], base_gain_pp: float, reps: int = 4000,
                   seed: int = 0) -> dict | None:
    """Validity control: the RL policy already emits \\boxed{}, so its format gain should be small.

    A comparable gain on the RL arms means the contrast is not isolating a base-model formatting
    effect, and the mechanism verdict should not be reported as if it were.
    """
    if not {"s1_150_abel", "s1_150_boxed"} <= set(arms):
        return None
    c = contrast(arms["s1_150_boxed"], arms["s1_150_abel"], "answer_correct", reps=reps, seed=seed)
    rl_gain = c["delta"] * 100
    limit = RL_DELTA_FRACTION * abs(base_gain_pp)
    return {"rl_gain_pp": rl_gain, "limit_pp": limit, "passes": bool(abs(rl_gain) <= limit)}


def mechanism_report(arms: dict[str, pd.DataFrame], reps: int = MECHANISM_REPS,
                     seed: int = MECHANISM_SEED):
    """Run the pre-registration end to end. Returns (lines, result dict)."""
    need = ["base_abel", "base_boxed"]
    missing = [a for a in need if a not in arms]
    if missing:
        return ([f"mechanism decomposition: INCOMPLETE -- missing {missing}. "
                 "See docs/mechanism-prereg.md; no partial verdict is computed."],
                {"verdict": "INCOMPLETE", "missing": missing})
    dec = decompose(arms["base_abel"], arms["base_boxed"], reps=reps, seed=seed)
    sig = signature_checks(arms["base_abel"], arms["base_boxed"])
    verdict = mechanism_verdict(dec, sig)
    rl = rl_delta_check(arms, dec["accuracy_gain_pp"], reps=reps, seed=seed)

    lines = ["", "=" * 92,
             "PRE-REGISTERED MECHANISM DECOMPOSITION (docs/mechanism-prereg.md)",
             "=" * 92,
             f"accuracy gain to explain (boxed - abel): {dec['accuracy_gain_pp']:+.2f} pp "
             f"over {dec['n_problems']} problems"]
    if dec["premise_holds"]:
        lines += [f"  D (delimiter share) = {dec['D']:.2f}     "
                  f"L (length share) = {dec['L']:.2f}",
                  f"  D - L = {dec['d_minus_l']:+.2f} [{dec['dl_lo']:+.2f}, {dec['dl_hi']:+.2f}]"
                  f"{'*' if dec['dl_excludes_zero'] else ' (covers 0)'}",
                  f"  unstable resamples (gain not positive): {dec['unstable_resamples']:.1%}",
                  "",
                  "  signatures on base_abel: "
                  f"R/pf={sig['r_share_of_failures']:.2f}  "
                  f"truncation-shaped={sig['truncation_share_of_failures']:.2f}  "
                  f"len-ratio={sig['length_ratio']:.2f}  terseness={sig['terseness']:+.2f}",
                  # the length statistics above are medians over a mixed population: read them
                  # next to these, never on their own
                  f"    length context: tool-integrated traces {sig['tir_share']:.0%} of the arm "
                  f"(they drive the median), 2+ boxed {sig['multi_boxed_share']:.1%} "
                  "(scored off the last one)",
                  f"    delimiter checks: {sig['delimiter']}",
                  f"    length checks:    {sig['length']}"]
        for m in ("delimiter", "length"):
            if sig[f"{m}_falsified"]:
                lines.append(f"  M-{m} is FALSIFIED outright by its own criterion.")
        if sig["delimiter_falsified"] and sig["length_falsified"]:
            lines.append("  BOTH mechanisms falsified: the gain is neither a scoring artifact nor "
                         "a budget artifact, and STATUS.md SS-IV must be rewritten.")
    lines += [f"\n  VERDICT: {verdict['verdict']}", f"  {verdict['why']}"]
    if rl is not None:
        lines.append(f"  rl_delta_check: RL format gain {rl['rl_gain_pp']:+.2f} pp vs limit "
                     f"{rl['limit_pp']:.2f} pp -- {'PASS' if rl['passes'] else 'FAIL'}")
        if not rl["passes"]:
            lines.append("    the RL arms show a comparable format gain, so this contrast is not "
                         "isolating a base-model formatting effect; do not report the verdict "
                         "above as if it were.")
    else:
        lines.append("  rl_delta_check: not run (RL arms have not landed)")
    return lines, {**dec, **verdict, "signatures": sig, "rl_delta_check": rl}


def report(arms: dict[str, pd.DataFrame], reps: int = 4000, seed: int = 0) -> tuple[list[str], pd.DataFrame]:
    """Printable lines plus the per-arm table."""
    rows = [arm_stats(df, arm, reps=reps, seed=seed) for arm, df in sorted(arms.items())]
    table = pd.DataFrame(rows)
    lines = [f"arms present: {sorted(arms)}",
             f"arms not landed: {[a for a in (PREDICTED_HIGH, *PREDICTED_LOW) if a not in arms] or 'none'}",
             # State the resampling unit where the numbers are, not only in the source: the n
             # completions of one problem are correlated, so resampling completions would give
             # intervals that are too narrow.
             f"CIs: bootstrap over PROBLEMS ({reps} resamples, seed {seed}), not over completions.",
             "",
             f"{'arm':>14} {'probs':>6} {'traces':>7} {'parse-fail %':>26} {'accuracy %':>26} {'stale':>6}"]
    for r in rows:
        lines.append(
            f"{r['arm']:>14} {r['problems']:>6} {r['traces']:>7} "
            f"{r['parse_failure_rate'] * 100:>10.2f} [{r['pf_lo'] * 100:>6.2f}, {r['pf_hi'] * 100:>6.2f}] "
            f"{r['accuracy'] * 100:>10.2f} [{r['acc_lo'] * 100:>6.2f}, {r['acc_hi'] * 100:>6.2f}] "
            f"{r['stored_flag_disagreements']:>6}")
    if table["stored_flag_disagreements"].sum():
        lines.append("  WARNING: the recomputed strict scorer disagrees with the stored "
                     "parse_failed column; the scorer changed since the dump -- resolve before quoting.")

    lines += ["", "what the unreadable completions look like (a failure far LONGER than the "
                  "readable ones and never boxed is a token-budget failure, not a format one):",
              f"{'arm':>14} {'failures':>9} {'tried to box':>13} {'right anyway':>13} "
              f"{'median chars':>13} {'vs readable':>12} {'2+ boxed':>11} {'TIR':>8}"]
    for arm, df in sorted(arms.items()):
        p = failure_profile(df)
        lenient = f"{p['lenient_correct_share'] * 100:>12.1f}%" if "lenient_correct_share" in p else f"{'n/a':>13}"
        lines.append(f"{arm:>14} {p['failures']:>9} {p['boxed_attempted'] * 100:>12.1f}%{lenient} "
                     f"{p['median_chars']:>13.0f} {p['median_chars_readable']:>12.0f} "
                     f"{p['multi_boxed_share'] * 100:>10.1f}% {p['tir_share'] * 100:>7.1f}%")

    v = format_verdict(arms, reps=reps, seed=seed)
    lines += ["", f"prediction (base_abel HIGH, others LOW): {v['verdict']}"]
    for arm, c in v.get("contrasts", {}).items():
        note = "" if c["full_overlap"] else f"  (only the {c['n_problems']} shared problems)"
        lines.append(f"  base_abel - {arm:<12} {c['delta'] * 100:+7.2f} pp "
                     f"[{c['lo'] * 100:+7.2f}, {c['hi'] * 100:+7.2f}]"
                     f"{'*' if c['significant'] else ' (n.s.)'}{note}")
    if "reason" in v:
        lines.append(f"  {v['reason']}")

    acc = accounting(arms, reps=reps, seed=seed)
    if acc:
        lines += ["", "does the parse-failure drop account for the base \\boxed{} gain?",
                  f"  accuracy gain  boxed - abel : {acc['accuracy_gain_pp']:+6.2f} pp "
                  f"[{acc['acc_lo_pp']:+6.2f}, {acc['acc_hi_pp']:+6.2f}]",
                  f"  parse-fail drop abel - boxed: {acc['parse_failure_drop_pp']:+6.2f} pp "
                  f"[{acc['pf_lo_pp']:+6.2f}, {acc['pf_hi_pp']:+6.2f}]"]
        if acc["upper_bound_share"] is None:
            lines.append("  accuracy gain is not positive on these traces: the premise of the "
                         "+24.21 pp question does not reproduce here -- report that, not a share.")
        else:
            ub = acc["upper_bound_share"]
            lines.append(f"  upper bound on the artifact share: {ub:.2f}"
                         "  (every unreadable completion counted as correct)")
            if ub < 1:
                lines.append(f"  -> even counting every unreadable completion as correct, the "
                             f"format artifact covers at most {ub:.0%} of the gain; the rest is "
                             "not a scoring artifact.")
            else:
                lines.append("  -> the artifact is large enough to account for the whole gain in "
                             "principle; the permissive estimate is what decides it.")
            if acc.get("lenient_share") is not None:
                sh = acc["lenient_share"]
                lines.append(f"  permissive-extraction estimate:     {sh:.2f}"
                             f"  (unreadable AND actually right: "
                             f"{acc['lenient_recoverable_drop_pp']:+.2f} pp)")
                lines.append(f"  -> {sh:.0%} of the gain is answers the strict scorer could not "
                             + ("read: the STATUS.md scorer-artifact reading holds."
                                if sh >= 0.5 else
                                "read: too little to support the STATUS.md scorer-artifact "
                                "reading, which must be rewritten."))
    return lines, table


def run(directory, reps: int = 4000, seed: int = 0, recompute: bool = True,
        lenient: bool = True, out_csv=None, mechanism: bool = False):
    """Load every landed arm and report. Returns (lines, per-arm table, scored arms)."""
    paths = discover(directory)
    if not paths:
        return [f"no traces_*.parquet in {directory}; nothing has landed yet."], pd.DataFrame(), {}
    arms = {arm: score_arm(load_traces(p), recompute=recompute, lenient=lenient)
            for arm, p in paths.items()}
    lines, table = report(arms, reps=reps, seed=seed)
    if mechanism:
        lines += mechanism_report(arms, reps=reps, seed=seed)[0]
    if out_csv is not None:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_csv, index=False)
        lines.append(f"\nwrote {out_csv}")
    return lines, table, arms


def main(argv=None):
    ap = argparse.ArgumentParser(description="Parse-failure statistics from the traces_* family.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dir", help="local directory holding traces_*.parquet")
    src.add_argument("--s3", help="S3 prefix to sync traces FROM (read-only)")
    ap.add_argument("--cache", default="/tmp/format_traces", help="download target for --s3")
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-recompute", action="store_true",
                    help="trust the stored parse_failed column instead of re-running the scorer")
    ap.add_argument("--no-lenient", action="store_true",
                    help="skip the permissive-extraction diagnostic on unparseable completions")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--mechanism", action="store_true",
                    help="run the pre-registered delimiter-vs-length decomposition "
                         "(docs/mechanism-prereg.md); needs both base arms")
    ap.add_argument("--json", action="store_true", help="also print the verdict as JSON")
    a = ap.parse_args(argv)

    directory = sync_from_s3(a.s3, a.cache) if a.s3 else a.dir
    lines, table, arms = run(directory, reps=a.reps, seed=a.seed, recompute=not a.no_recompute,
                             lenient=not a.no_lenient, out_csv=a.out_csv, mechanism=a.mechanism)
    print("\n".join(lines))
    if a.json and arms:
        print("TRACE_STATS_JSON", json.dumps(
            {"arms": table.to_dict("records"),
             "verdict": format_verdict(arms, reps=a.reps, seed=a.seed)["verdict"]}, default=float))
    return table


if __name__ == "__main__":
    main()
