"""Tests for n-gram decontamination (passk/data/decontaminate.py, audit T4.3).

Encode WHY each part matters: an exact (formatting-insensitive) leak and a high-overlap
near-duplicate must both be caught, while a genuinely distinct eval problem must NOT be
flagged (false positives would shrink the eval for no reason). $0, offline.
"""
import pytest

from passk.data.decontaminate import (
    containment,
    find_contaminated,
    normalize,
    report,
    word_ngrams,
)


def test_normalize_is_case_and_whitespace_insensitive():
    assert normalize("  What  IS\n2+2? ") == "what is 2+2?"


def test_word_ngrams_count_and_short_fallback():
    assert word_ngrams("a b c d", 3) == {"a b c", "b c d"}
    # fewer than n words -> the whole text is one gram (short problems still compare)
    assert word_ngrams("a b", 3) == {"a b"}
    assert word_ngrams("", 3) == set()


def test_containment_full_partial_none():
    corpus = word_ngrams("the quick brown fox jumps over", 3)
    assert containment("the quick brown fox", corpus, 3) == pytest.approx(1.0)       # all in
    assert containment("the quick brown elephant", corpus, 3) == pytest.approx(0.5)  # 1 of 2
    assert containment("totally unrelated random words here", corpus, 3) == 0.0      # none


def test_exact_match_flagged_despite_formatting():
    train = [{"problem": "What is 2+2?"}]
    eval_ = [{"id": "x", "problem": "  what  is 2+2? "}]   # same modulo case/space
    flagged = find_contaminated(eval_, train, n=3, threshold=0.99)
    assert len(flagged) == 1 and flagged[0]["exact"] is True


def test_near_duplicate_flagged_by_containment():
    train = [{"problem": "the quick brown fox jumps over the lazy dog"}]
    eval_ = [{"id": "y", "problem": "the quick brown fox jumps over"}]  # high n-gram overlap
    flagged = find_contaminated(eval_, train, n=3, threshold=0.8)
    assert len(flagged) == 1 and flagged[0]["containment"] >= 0.8


def test_distinct_problem_not_flagged():
    train = [{"problem": "the quick brown fox jumps over the lazy dog"}]
    eval_ = [{"id": "z", "problem": "compute the integral of x squared from zero to one"}]
    assert find_contaminated(eval_, train, n=3, threshold=0.8) == []


def test_report_rate():
    train = [{"problem": "a b c d e"}]
    eval_ = [{"id": "1", "problem": "a b c d e"}, {"id": "2", "problem": "no overlap at all here"}]
    rep = report(eval_, train, n=3, threshold=0.8)
    assert rep["n_eval"] == 2 and rep["n_flagged"] == 1 and rep["rate"] == pytest.approx(0.5)
