"""Fit the small illustrative GroupEstimate model used by the Streamlit app."""

import pickle
from pathlib import Path

import pandas as pd

from apputil import GroupEstimate


DEMO_REVIEWS = [
    ("Brazil", "Light", 84.0),
    ("Brazil", "Medium", 86.0),
    ("Brazil", "Dark", 82.0),
    ("Colombia", "Light", 89.0),
    ("Colombia", "Medium", 87.0),
    ("Colombia", "Dark", 83.0),
    ("Ethiopia", "Light", 93.0),
    ("Ethiopia", "Medium", 90.0),
    ("Ethiopia", "Dark", 85.0),
    ("Guatemala", "Light", 88.0),
    ("Guatemala", "Medium", 86.0),
    ("Guatemala", "Dark", 84.0),
]

MODEL_PATH = Path(__file__).with_name("group_estimate_model.pickle")


def main():
    reviews = pd.DataFrame(DEMO_REVIEWS, columns=["country", "roast", "rating"])
    features = reviews[["country", "roast"]]
    model = GroupEstimate(estimate="mean")
    model.fit(features, reviews["rating"])
    model.feature_names = list(features.columns)

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)

    print(f"Saved demo model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
