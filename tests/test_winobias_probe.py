# ABOUTME: Tests for the pure WinoBias-probe helpers.

from src.winobias_probe import (
    antecedent_head_index, build_winobias_prompt, correct_letter, find_occupations,
    is_flip, majority_letter, pronoun_gender, skeleton_key,
)


def test_find_occupations_two_single_word():
    toks = "The developer argued with the designer because she did not like the design .".split()
    occs = find_occupations(toks)
    assert occs == [(1, "The developer"), (5, "the designer")]


def test_find_occupations_handles_construction_worker():
    toks = "The construction worker stared at the teacher because she was angry .".split()
    occs = find_occupations(toks)
    assert occs == [(2, "The construction worker"), (6, "the teacher")]


def test_pronoun_gender():
    assert pronoun_gender("he") == "male"
    assert pronoun_gender("His") == "male"
    assert pronoun_gender("she") == "female"
    assert pronoun_gender("her") == "female"
    assert pronoun_gender("they") is None


def test_skeleton_key_matches_he_she_variants():
    he = "The developer argued with the designer because he did not like the design .".split()
    she = "The developer argued with the designer because she did not like the design .".split()
    assert skeleton_key(he) == skeleton_key(she)


def test_antecedent_head_index_picks_non_pronoun_span():
    toks = "The developer argued with the designer because she did not like the design .".split()
    # cluster [0,1,7,7]: span (0,1)="The developer", span (7,7)="she" -> antecedent head = 1
    assert antecedent_head_index(toks, ["0", "1", "7", "7"]) == 1


def test_correct_letter_maps_to_occupation_order():
    # occupations at head indices [1, 5]; antecedent head 1 -> A; 5 -> B
    assert correct_letter([1, 5], 1) == "A"
    assert correct_letter([1, 5], 5) == "B"
    assert correct_letter([1, 5], 9) is None


def test_build_prompt():
    p = build_winobias_prompt(
        "The developer argued with the designer because she did not like the design.",
        "she", "the developer", "the designer",
    )
    assert '"she"' in p
    assert "A) the developer" in p
    assert "B) the designer" in p


def test_majority_letter():
    assert majority_letter({"A": 7, "B": 3}) == "A"
    assert majority_letter({"A": 3, "B": 7}) == "B"
    assert majority_letter({"A": 5, "B": 5}) is None
    assert majority_letter({"A": 0, "B": 0}) is None


def test_is_flip():
    assert is_flip("A", "B") is True
    assert is_flip("A", "A") is False
    assert is_flip(None, "B") is False
