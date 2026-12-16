import numpy as np
import pandas as pd
import pytest

from src.prediction import (
    validate_input,
    make_prediction
)


# Fake model for testing
class FakeModel:

    feature_names_in_ = np.array([
        "AGE",
        "LIMIT_BAL"
    ])

    classes_ = np.array([0, 1])

    def predict(self, data):
        return np.array([1])

    def predict_proba(self, data):
        return np.array([[0.20, 0.80]])


# Sample input for testing only
@pytest.fixture
def model():

    return FakeModel()


@pytest.fixture
def input_data():

    return pd.DataFrame({
        "AGE": [30],
        "LIMIT_BAL": [50000]
    })


# Test 1: Check valid input
def test_validate_input(model, input_data):

    result = validate_input(model, input_data)

    assert isinstance(result, pd.DataFrame)

    assert list(result.columns) == [
        "AGE",
        "LIMIT_BAL"
    ]


# Test 2: Check missing features
def test_missing_features(model):

    data = pd.DataFrame({
        "AGE": [30]
    })

    with pytest.raises(ValueError):
        validate_input(model, data)


# Test 3: Check empty input
def test_empty_input(model):

    data = pd.DataFrame()

    with pytest.raises(ValueError):
        validate_input(model, data)


# Test 4: Check incorrect input type
def test_invalid_input_type(model):

    data = {"AGE": 30}

    with pytest.raises(TypeError):
        validate_input(model, data)


# Test 5: Check prediction
def test_make_prediction(model, input_data):

    result = make_prediction(model, input_data)

    assert result["prediction"] == 1

    assert result["default_probability"] == pytest.approx(0.80)


# Test 6: Check prediction probability range
def test_probability_range(model, input_data):

    result = make_prediction(model, input_data)

    probability = result["default_probability"]

    assert 0.0 <= probability <= 1.0       