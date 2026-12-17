
"""Train valence and arousal models using DEAM song-level features."""

from pathlib import Path
import urllib.request

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


BASE = Path(__file__).resolve().parent

DATA = BASE / "data"
MODEL = BASE / "model" / "deam_mood_model.joblib"

CSV = DATA / "deam_song_level_features.csv"
COLS = DATA / "columns.csv"

CSV_URL = (
    "https://github.com/asher0913/deam-song-level-features/"
    "releases/download/1/deam_song_level_features.csv"
)

COLS_URL = (
    "https://raw.githubusercontent.com/asher0913/"
    "deam-song-level-features/main/columns.csv"
)


def download(url, path):
    if not path.exists():
        print(f"Downloading {path.name}...")
        urllib.request.urlretrieve(url, path)


def main():
    DATA.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)

    # Download the compact dataset and its feature dictionary.
    download(CSV_URL, CSV)
    download(COLS_URL, COLS)

    print("Reading dataset...")

    df = pd.read_csv(CSV)
    meta = pd.read_csv(COLS)

    # Select only original-value, mean-statistic, mean-aggregation features.
    selected = meta[
        (meta["value_or_delta"] == "value")
        & (meta["window_statistic"] == "mean")
        & (meta["song_aggregation"] == "mean")
    ].copy()

    if len(selected) != 65:
        raise ValueError(
            f"Expected 65 acoustic features, but found {len(selected)}."
        )

    feature_cols = selected["column"].astype(str).tolist()

    descriptors = dict(
        zip(
            selected["column"].astype(str),
            selected["low_level_descriptor"].astype(str)
        )
    )

    missing_columns = [
        col for col in feature_cols if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Some selected features are missing from the dataset: "
            + ", ".join(missing_columns[:10])
        )

    print("Selected acoustic features:", len(feature_cols))

    # Prepare input features and target values.
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    y = df[["valence_mean", "arousal_mean"]].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Remove rows without valid target ratings.
    valid_rows = y.notna().all(axis=1)

    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    models = {}
    scores = {}

    print("Training models...")

    for target in ["valence_mean", "arousal_mean"]:

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "forest",
                RandomForestRegressor(
                    n_estimators=140,
                    max_depth=12,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ])

        model.fit(X_train, y_train[target])

        predictions = model.predict(X_test)

        models[target] = model

        scores[target] = {
            "MAE": round(
                float(mean_absolute_error(
                    y_test[target], predictions
                )),
                3
            ),
            "R2": round(
                float(r2_score(
                    y_test[target], predictions
                )),
                3
            )
        }

    # Save both trained models and the feature mapping.
    joblib.dump(
        {
            "models": models,
            "feature_cols": feature_cols,
            "descriptors": descriptors,
            "dataset": "DEAM song-level features",
            "scores": scores
        },
        MODEL
    )

    print("\nTRAINING COMPLETE")
    print("------------------------------")
    print("Dataset rows:", len(X))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Features:", len(feature_cols))

    for target, result in scores.items():
        print(
            f"{target}: "
            f"MAE = {result['MAE']}, "
            f"R2 = {result['R2']}"
        )

    print("\nSaved model:", MODEL)

    print(
        "\nNote: The model predicts valence and arousal. "
        "The six mood labels are approximate interpretations "
        "of these predictions."
    )


if __name__ == "__main__":
    main()
