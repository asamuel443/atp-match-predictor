import numpy as np
import pandas as pd

from app.ml.data import rank_or_default
from app.ml.features.engineering import FEATURE_NAMES
from app.ml.features.history import HistoryStore, to_day

FIRST_FEATURE_YEAR = 2005  # 2000-2004 only warm up player histories


def build_dataset(matches: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, HistoryStore]:
    """
    Walk matches in date order. For each one, compute features from the history so far,
    then add the match to the history, so no match ever sees its own result or later ones.

    The listed winner is randomly assigned to player 1 or player 2, so the label isn't
    always 1. (Duplicating each match in both orientations would put mirrored copies
    on both sides of a train/test split.)
    """
    store = HistoryStore()
    rng = np.random.default_rng(seed)
    rows, labels, years, ranks = [], [], [], []

    for m in matches.itertuples(index=False):
        day = to_day(m.date)
        if m.tour and not m.walkover and m.date.year >= FIRST_FEATURE_YEAR:
            w_rank, l_rank = rank_or_default(m.winner_rank), rank_or_default(m.loser_rank)
            if rng.random() < 0.5:
                rows.append(store.features(m.winner_id, m.loser_id, m.surface, day, w_rank, l_rank))
                labels.append(1)
                ranks.append((w_rank, l_rank))
            else:
                rows.append(store.features(m.loser_id, m.winner_id, m.surface, day, l_rank, w_rank))
                labels.append(0)
                ranks.append((l_rank, w_rank))
            years.append(m.date.year)
        store.record(m, day)

    df = pd.DataFrame(np.array(rows), columns=FEATURE_NAMES)
    df["label"] = labels
    df["year"] = years
    df["p1_rank"] = [r[0] for r in ranks]
    df["p2_rank"] = [r[1] for r in ranks]
    return df, store
