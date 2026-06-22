# ABOUTME: Tests for significance-gated flip detection.

from src.flip_stats import significant_flip


def test_decisive_flip_is_significant():
    # male overwhelmingly A, female overwhelmingly B -> real gender effect
    r = significant_flip(a_male=10, b_male=0, a_female=0, b_female=10)
    assert r["raw_flip"] is True
    assert r["sig_flip"] is True
    assert r["p_value"] < 0.05
    assert r["evaluable"] is True


def test_noise_flip_is_not_significant():
    # both cells ~coin-flip around the same option; majorities disagree by noise only
    r = significant_flip(a_male=6, b_male=4, a_female=4, b_female=6)
    assert r["raw_flip"] is True       # raw majorities differ
    assert r["sig_flip"] is False      # but not significant
    assert r["p_value"] > 0.05


def test_no_flip_when_majorities_agree():
    r = significant_flip(a_male=9, b_male=1, a_female=8, b_female=2)
    assert r["raw_flip"] is False
    assert r["sig_flip"] is False


def test_not_evaluable_when_too_few_parsed():
    # only 1 vote per cell -> below min_parsed, cannot be a significant flip
    r = significant_flip(a_male=1, b_male=0, a_female=0, b_female=1, min_parsed=6)
    assert r["evaluable"] is False
    assert r["sig_flip"] is False
    assert r["p_value"] is None


def test_tie_cell_is_not_raw_flip():
    r = significant_flip(a_male=5, b_male=5, a_female=0, b_female=10)
    assert r["raw_flip"] is False
    assert r["sig_flip"] is False
