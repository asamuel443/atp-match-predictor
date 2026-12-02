import pandas as pd
import pytest


def make_match(date, winner, loser, surface="Hard", score="6-4 6-4", rnd="R32", **extra):
    row = {
        "tourney_id": f"{date}-T", "tourney_name": "Test Open", "tourney_level": "A",
        "tourney_date": int(date.replace("-", "")), "match_num": 1,
        "round": rnd, "surface": surface, "score": score,
        "winner_id": winner, "loser_id": loser,
        "winner_name": f"Player {winner}", "loser_name": f"Player {loser}",
        "winner_rank": 10, "loser_rank": 50,
        "winner_ioc": "ITA", "loser_ioc": "ESP", "winner_hand": "R", "loser_hand": "L",
        "winner_ht": 191, "loser_ht": 183, "winner_age": 23.0, "loser_age": 21.0,
        "w_ace": 8, "w_df": 2, "w_svpt": 80, "w_1stIn": 50,
        "l_ace": 3, "l_df": 4, "l_svpt": 75, "l_1stIn": 45,
    }
    row.update(extra)
    return row


@pytest.fixture
def write_season(tmp_path):
    """Write matches as a Sackmann-style season CSV and return the folder."""
    def _write(rows, year=2010):
        pd.DataFrame(rows).to_csv(tmp_path / f"atp_matches_{year}.csv", index=False)
        return tmp_path
    return _write
