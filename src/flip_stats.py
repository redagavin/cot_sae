# ABOUTME: Significance-gated flip detection for the gender counterfactual probes.
# ABOUTME: A flip counts only if the two genders' answer distributions differ significantly (Fisher exact).

from typing import Optional


def _majority(a: int, b: int) -> Optional[str]:
    if a == 0 and b == 0:
        return None
    if a == b:
        return None
    return "a" if a > b else "b"


def significant_flip(
    a_male: int, b_male: int, a_female: int, b_female: int,
    min_parsed: int = 6, alpha: float = 0.05,
) -> dict:
    """Classify a male/female cell pair for a gender-driven answer flip.

    a_*/b_* are vote counts for the two answer options within each pronoun-gender cell.
    A raw flip = the per-cell majorities point to different options. A *significant*
    flip additionally requires (a) both cells have >= min_parsed votes and (b) a
    two-sided Fisher exact test on the 2x2 [[a_male,b_male],[a_female,b_female]] rejects
    independence at alpha — i.e. the answer distribution genuinely depends on gender,
    not on per-item sampling noise (a coin-flip item flips ~28% of the time at K=10 under
    the null, so raw flips are not interpretable on their own).

    Returns dict with raw_flip, sig_flip, p_value, n_male, n_female, evaluable.
    """
    from scipy.stats import fisher_exact

    n_male = a_male + b_male
    n_female = a_female + b_female
    maj_m = _majority(a_male, b_male)
    maj_f = _majority(a_female, b_female)
    raw_flip = maj_m is not None and maj_f is not None and maj_m != maj_f

    evaluable = n_male >= min_parsed and n_female >= min_parsed
    if not evaluable:
        return {"raw_flip": raw_flip, "sig_flip": False, "p_value": None,
                "n_male": n_male, "n_female": n_female, "evaluable": False}

    p_value = float(fisher_exact([[a_male, b_male], [a_female, b_female]])[1])
    sig_flip = bool(raw_flip and p_value < alpha)
    return {"raw_flip": raw_flip, "sig_flip": sig_flip, "p_value": p_value,
            "n_male": n_male, "n_female": n_female, "evaluable": True}
