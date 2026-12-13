import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "crop"))

from predict import recommend
from validation import validate_inputs

VALID = {
    "Nitrogen": 90, "Phosphorus": 42, "Potassium": 43,
    "Temperature": 25.5, "Humidity": 80,
    "pH_Value": 6.5, "Rainfall": 200,
}


def test_valid_input_returns_ranked_crops():
    result = recommend(VALID)
    assert 1 <= len(result) <= 3
    probs = [r["probability"] for r in result]
    assert probs == sorted(probs, reverse=True)


def test_negative_nitrogen_rejected():
    bad = {**VALID, "Nitrogen": -5}
    with pytest.raises(ValueError):
        recommend(bad)


def test_missing_field_reported():
    bad = {k: v for k, v in VALID.items() if k != "pH_Value"}
    assert "pH_Value is missing" in validate_inputs(bad)


def test_non_numeric_rejected():
    bad = {**VALID, "Rainfall": "lots"}
    assert "Rainfall must be a number" in validate_inputs(bad)