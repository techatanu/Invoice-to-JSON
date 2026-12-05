import random

import pytest

from invoice2json.gstin import (
    STATE_CODES,
    check_digit,
    generate_gstin,
    gstin_problems,
    is_valid_gstin,
    state_code_of,
)

# Published sample GSTINs (GST documentation / GSP sandbox) whose check digits
# were confirmed independently of this code.
KNOWN_VALID = ["27AAPFU0939F1ZV", "33GSPTN0231G1ZM"]


@pytest.mark.parametrize("gstin", KNOWN_VALID)
def test_known_valid_gstins_have_no_problems(gstin):
    assert gstin_problems(gstin) == []
    assert is_valid_gstin(gstin)


def test_check_digit_matches_published_sample():
    assert check_digit("27AAPFU0939F1Z") == "V"
    assert check_digit("33GSPTN0231G1Z") == "M"


def test_lowercase_and_spaces_are_tolerated():
    assert is_valid_gstin(" 27aapfu0939f1zv ")


@pytest.mark.parametrize("wrong_last", ["W", "0", "A"])
def test_wrong_check_digit_is_rejected(wrong_last):
    assert "check_digit" in gstin_problems("27AAPFU0939F1Z" + wrong_last)


def test_transposed_characters_are_caught_by_check_digit():
    # swap two PAN digits: format still fine, checksum must catch it
    assert "check_digit" in gstin_problems("27AAPFU9039F1ZV")


@pytest.mark.parametrize("bad", ["", "27AAPFU0939F1Z", "27AAPFU0939F1ZVX"])
def test_wrong_length_is_rejected(bad):
    assert "length" in gstin_problems(bad)


def test_unknown_state_code_is_rejected():
    body = "00AAPFU0939F1Z"
    assert "state_code" in gstin_problems(body + check_digit(body))


def test_bad_pan_holder_type_is_rejected():
    # 4th PAN character must be a holder type (P, C, F, ...); X is not one
    body = "27AAPXU0939F1Z"
    assert "pan" in gstin_problems(body + check_digit(body))


def test_entity_code_zero_is_rejected():
    body = "27AAPFU0939F0Z"
    assert "entity" in gstin_problems(body + check_digit(body))


def test_fourteenth_char_must_be_z():
    body = "27AAPFU0939F1Y"
    assert "z" in gstin_problems(body + check_digit(body))


@pytest.mark.parametrize(
    "place, want",
    [
        ("27", "27"),
        ("29-Karnataka", "29"),
        ("Karnataka", "29"),
        ("  tamil nadu ", "33"),
        ("Delhi (07)", "07"),
        ("Atlantis", None),
        (None, None),
        ("", None),
    ],
)
def test_state_code_of(place, want):
    assert state_code_of(place) == want


def test_generated_gstins_are_valid_and_use_requested_state():
    rng = random.Random(7)
    for _ in range(50):
        g = generate_gstin(rng, state_code="29")
        assert g.startswith("29")
        assert gstin_problems(g) == []


def test_generator_is_deterministic_for_a_seed():
    a = [generate_gstin(random.Random(1)) for _ in range(3)]
    b = [generate_gstin(random.Random(1)) for _ in range(3)]
    assert a == b
    assert all(g[:2] in STATE_CODES for g in a)
