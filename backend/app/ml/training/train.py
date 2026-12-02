"""
Trains all models on Jeff Sackmann's ATP match data and evaluates them on held-out recent seasons.
Run: python -m app.ml.training.train

Data source: https://github.com/JeffSackmann/tennis_atp
"""

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.core.config import get_settings
from app.ml.data import load_matches
from app.ml.features.engineering import FEATURE_NAMES
from app.ml.models.elo_model import EloModel
from app.ml.models.kde_model import KDEModel
from app.ml.training.dataset import build_dataset

TEST_SEASONS = 3          # the most recent seasons are held out for evaluation
ACTIVE_YEARS = 3          # players served by the API must have played within this window


def make_models() -> dict:
    return {
        "logistic": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0)),
        ]),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300, num_leaves=15, learning_rate=0.05,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=42, verbose=-1,
        ),
    }


def metrics(y_true: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "accuracy": float(accuracy_score(y_true, p >= 0.5)),
        "log_loss": float(log_loss(y_true, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, p)),
    }


def rank_baseline_accuracy(test: pd.DataFrame) -> float:
    """How often the higher-ranked player wins. Equal ranks count as a coin flip."""
    p1_favored = np.sign(test["p2_rank"] - test["p1_rank"])
    correct = np.where(p1_favored == 0, 0.5, (p1_favored > 0) == (test["label"] == 1))
    return float(correct.mean())


def train_and_save() -> dict:
    settings = get_settings()
    model_dir = Path(settings.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Sackmann ATP data...")
    matches = load_matches()
    final_year = int(matches["date"].dt.year.max())
    test_start = final_year - TEST_SEASONS + 1
    tour = matches[matches["tour"]]
    print(f"  {len(tour):,} tour-level matches, plus {len(matches) - len(tour):,} Challenger/qualifying matches for ratings and form")
    print(f"  {matches['date'].min():%Y-%m-%d} to {matches['date'].max():%Y-%m-%d}")

    print("Building features (chronological, no look-ahead)...")
    dataset, store = build_dataset(matches)
    train = dataset[dataset["year"] < test_start]
    test = dataset[dataset["year"] >= test_start]
    X_train, y_train = train[FEATURE_NAMES].to_numpy(), train["label"].to_numpy()
    X_test, y_test = test[FEATURE_NAMES].to_numpy(), test["label"].to_numpy()
    print(f"  train: {len(train):,} matches ({train['year'].min()}-{test_start - 1})")
    print(f"  test:  {len(test):,} matches ({test_start}-{final_year})")

    results = {}
    for name, rule in (("kde", KDEModel()), ("elo", EloModel())):
        results[name] = metrics(y_test, np.array([rule.predict_proba(x) for x in X_test]))
        print(f"  {name:9s} test accuracy {results[name]['accuracy']:.1%}  log loss {results[name]['log_loss']:.4f}  (no training)")

    models = make_models()
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = metrics(y_test, model.predict_proba(X_test)[:, 1])
        print(f"  {name:9s} test accuracy {results[name]['accuracy']:.1%}  log loss {results[name]['log_loss']:.4f}")

    baseline = rank_baseline_accuracy(test)
    print(f"  higher-ranked player wins: {baseline:.1%}")

    # Evaluation is done; refit on every season so served predictions use the latest data.
    print("Refitting on all seasons and saving...")
    X_all, y_all = dataset[FEATURE_NAMES].to_numpy(), dataset["label"].to_numpy()
    for name, model in models.items():
        model.fit(X_all, y_all)
        joblib.dump(model, model_dir / f"{name}.joblib")

    active_since = store.last_day - 365 * ACTIVE_YEARS
    with open(model_dir / "player_store.pkl", "wb") as f:
        pickle.dump(store.trimmed(active_since), f)

    scores = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "data_through": f"{tour['date'].max():%Y-%m-%d}",
        "latest_event": f"{tour.iloc[-1]['tourney_name']} {tour['date'].max():%Y}",
        "train_seasons": f"{int(train['year'].min())}-{test_start - 1}",
        "test_seasons": f"{test_start}-{final_year}",
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "baseline_rank_accuracy": baseline,
        "models": results,
    }
    with open(model_dir / "scores.json", "w") as f:
        json.dump(scores, f, indent=2)
    print(f"Done. Scores saved to {model_dir / 'scores.json'}")
    return scores


if __name__ == "__main__":
    train_and_save()
