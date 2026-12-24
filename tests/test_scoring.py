"""Scoring rules for answers."""

import pytest

from localrag.evaluate import _normalize


@pytest.mark.parametrize("answer", ["15,000 RPM", "15 000 rpm", "15\u202f000 rpm", "15000 rpm"])
def test_thousands_separators_do_not_change_a_number(answer):
    assert _normalize("15 000 rpm") in _normalize(f"It is {answer}.")


def test_separate_numbers_are_not_joined():
    assert _normalize("at 20, 80 or 5, 1200 psi") == "at 20, 80 or 5, 1200 psi"
