"""Guard for the seed1 silent-zero failure (2026-06-26): the reward must score correctly when
loaded the way verl ACTUALLY loads it — by file path (custom_reward_function.path), not as a
normal package import. A prior fix passed the package-import tests but the file-path-loaded
module could not unpickle its grade fn into the process pool, so every reward came back 0.0
silently and wasted an 8-hour run. These tests reproduce verl's loading and the import-time
self-check, so that class of bug fails here in milliseconds instead of on a paid GPU.
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

_REWARD_PATH = Path(__file__).resolve().parent.parent / "passk" / "train" / "verl_reward.py"
_POWER_TOWER = r"\boxed{2^{2^{2^{2^{2^{2^{2^{2^{2^{2}}}}}}}}}}"


def _load_as_verl_does():
    # verl: importlib.util.spec_from_file_location on the path, NOT `import passk.train.verl_reward`.
    # Importing also runs verl_reward._self_check(), which raises if the grading pool is broken.
    spec = importlib.util.spec_from_file_location("custom_reward_fn_module", _REWARD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_as_verl_does()


def _score(sol, gold):
    return _MOD.compute_score(solution_str=sol, ground_truth=gold)["score"]


def test_filepath_loaded_reward_scores_correct_as_one():
    assert _score(r"\boxed{2}", "2") == 1.0
    assert _score(r"\boxed{\frac{1}{2}}", "0.5") == 1.0


def test_filepath_loaded_reward_scores_wrong_as_zero():
    assert _score(r"\boxed{3}", "2") == 0.0


def test_filepath_loaded_reward_kills_pathological_input_fast():
    t = time.time()
    assert _score(_POWER_TOWER, "2") == 0.0
    assert time.time() - t < 30


def test_a_correct_answer_does_not_silently_score_zero():
    # the exact regression: a batch of clearly-correct answers must NOT all come back 0.0.
    golds = ["2", "7", "100", "0.5"]
    sols = [r"\boxed{2}", r"\boxed{7}", r"\boxed{100}", r"\boxed{\frac{1}{2}}"]
    scores = [_score(s, g) for s, g in zip(sols, golds)]
    assert sum(scores) == 4.0, f"correct answers scored {scores} — grading is broken under file-path load"
