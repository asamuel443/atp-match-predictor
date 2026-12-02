"""
Training script: downloads Jeff Sackmann's tennis_atp repo data and trains all models.
Run: python -m app.ml.training.train

Data source: https://github.com/JeffSackmann/tennis_atp
"""

import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import brier_score_loss, log_loss
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from app.ml.features.engineering import (
    build_player_surface_profile,
    build_matchup_features,
    FEATURE_NAMES,
)
from app.core.config import get_settings

settings = get_settings()
MODEL_DIR = Path(settings.model_dir)
MODEL_DIR.mkdir(exist_ok=True)

SACKMANN_BASE = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master"
YEARS = list(range(2010, 2025))


def _safe_rank(v, default: int = 100) -> int:
    r = pd.to_numeric(v, errors="coerce")
    return default if pd.isna(r) else int(r)


def load_sackmann_data() -> pd.DataFrame:
    frames = []
    for year in YEARS:
        url = f"{SACKMANN_BASE}/atp_matches_{year}.csv"
        try:
            df = pd.read_csv(url)
            df["year"] = year
            frames.append(df)
            print(f"  loaded {year}: {len(df)} matches")
        except Exception as e:
            print(f"  skipped {year}: {e}")
    return pd.concat(frames, ignore_index=True)


def prepare_dataset(raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["tourney_date"], format="%Y%m%d", errors="coerce")
    raw = raw.dropna(subset=["date", "winner_id", "loser_id", "surface"])
    raw["surface"] = raw["surface"].str.strip().str.title()

    # Build a per-player match history indexed by player_id
    winner_rows = raw.rename(columns={
        "winner_id": "player_id", "loser_id": "opponent_id",
        "w_ace": "aces", "w_df": "df", "w_svpt": "svpt", "w_1stIn": "first_in",
    })
    winner_rows["won"] = 1
    winner_rows["set_diff"] = winner_rows.get("w_sets", pd.Series(1)) - winner_rows.get("l_sets", pd.Series(0))

    loser_rows = raw.rename(columns={
        "loser_id": "player_id", "winner_id": "opponent_id",
        "l_ace": "aces", "l_df": "df", "l_svpt": "svpt", "l_1stIn": "first_in",
    })
    loser_rows["won"] = 0
    loser_rows["set_diff"] = loser_rows.get("l_sets", pd.Series(0)) - loser_rows.get("w_sets", pd.Series(1))
    loser_rows["winner_id"] = loser_rows["opponent_id"]

    player_history = pd.concat([winner_rows, loser_rows], ignore_index=True)
    player_history = player_history[["player_id", "date", "surface", "won", "set_diff",
                                     "aces", "df", "svpt", "first_in", "winner_id"]]

    X_rows, y_rows = [], []

    print("Building feature matrix...")
    sample = raw.sample(min(len(raw), 20_000), random_state=42)

    for _, match in sample.iterrows():
        p1_id = str(match["winner_id"])
        p2_id = str(match["loser_id"])
        surface = match["surface"]
        ref_date = match["date"]

        p1_hist = player_history[
            (player_history["player_id"] == p1_id) & (player_history["date"] < ref_date)
        ].copy()
        p1_hist["winner_id"] = p1_hist["winner_id"].astype(str)

        p2_hist = player_history[
            (player_history["player_id"] == p2_id) & (player_history["date"] < ref_date)
        ].copy()
        p2_hist["winner_id"] = p2_hist["winner_id"].astype(str)

        p1_prof = build_player_surface_profile(p1_hist, p1_id, surface, ref_date)
        p2_prof = build_player_surface_profile(p2_hist, p2_id, surface, ref_date)

        p1_rank = _safe_rank(match.get("winner_rank"))
        p2_rank = _safe_rank(match.get("loser_rank"))

        feats = build_matchup_features(
            p1_prof, p2_prof,
            p1_rank, p2_rank,
            h2h_p1_wins=0, h2h_total=0,
            p1_sentiment=0.0, p2_sentiment=0.0,
        )
        X_rows.append(feats)
        y_rows.append(1)  # p1 is always the winner in this orientation

        # Mirror: flip p1/p2 so model isn't label-leaking
        feats_flipped = build_matchup_features(
            p2_prof, p1_prof,
            p2_rank, p1_rank,
            h2h_p1_wins=0, h2h_total=0,
            p1_sentiment=0.0, p2_sentiment=0.0,
        )
        X_rows.append(feats_flipped)
        y_rows.append(0)

    return np.array(X_rows), np.array(y_rows)


def train_and_save():
    print("Loading Sackmann ATP data...")
    raw = load_sackmann_data()
    print(f"Total matches loaded: {len(raw)}")

    X, y = prepare_dataset(raw)
    print(f"Feature matrix: {X.shape}, positives: {y.sum()}")

    models = {
        "logistic": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, C=1.0)),
        ]),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1,
        ),
    }

    scores = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        cv_scores = cross_val_score(model, X, y, cv=5, scoring="neg_log_loss")
        print(f"  CV log-loss: {-cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        model.fit(X, y)
        preds = model.predict_proba(X)[:, 1]
        scores[name] = {
            "brier": float(brier_score_loss(y, preds)),
            "log_loss": float(log_loss(y, preds)),
            "cv_log_loss_mean": float(-cv_scores.mean()),
        }
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
        print(f"  Saved to {MODEL_DIR}/{name}.joblib")

    import json
    with open(MODEL_DIR / "scores.json", "w") as f:
        json.dump(scores, f, indent=2)
    print("\nTraining complete. Scores saved to scores.json")
    return scores


if __name__ == "__main__":
    train_and_save()
