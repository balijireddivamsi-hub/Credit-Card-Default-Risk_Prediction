from pathlib import Path

import joblib
import pandas as pd


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Saved model path
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"


def load_model():
    """Load the trained ML pipeline."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


def validate_input(model, input_data):
    """Validate and arrange customer input columns."""

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if input_data.empty:
        raise ValueError("Input data cannot be empty.")

    # Read feature names saved during model training
    expected_features = getattr(
        model, "feature_names_in_", None
    )

    if expected_features is not None:

        expected_features = list(expected_features)

        missing_features = [
            col for col in expected_features
            if col not in input_data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features}"
            )

        # Arrange columns in training order
        input_data = input_data[expected_features]

    return input_data


def make_prediction(model, input_data):
    """Generate prediction and default probability."""

    input_data = validate_input(model, input_data)

    prediction = model.predict(input_data)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The model does not support predict_proba()."
        )

    probabilities = model.predict_proba(input_data)

    # Find the probability corresponding to default class 1
    classes = getattr(model, "classes_", None)

    if classes is None:
        raise ValueError(
            "Cannot identify model classes."
        )

    classes = list(classes)

    if 1 not in classes:
        raise ValueError(
            "Default class 1 was not found in model classes."
        )

    default_index = classes.index(1)

    result = {
        "prediction": int(prediction[0]),
        "default_probability": float(
            probabilities[0][default_index]
        )
    }

    return result