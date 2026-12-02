# ATP Match Predictor

**Compare any two ATP players and predict who wins on hard, clay or grass.** Pick two players by name and get their profiles, surface records, recent form and full head-to-head history, plus win probabilities from four models trained on over 25 years of tour-level matches, through Roland Garros 2026.

[![CI](https://github.com/asamuel443/atp-match-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/asamuel443/atp-match-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776ab)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![React](https://img.shields.io/badge/React-18-61dafb)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Sinner vs Alcaraz on clay: player profiles, surface records, recent form and four model predictions](docs/screenshot.png)

<details>
<summary>Full page: head-to-head history, model inputs and accuracy</summary>

![Full results page](docs/full-page.png)

</details>

## Results

Models are trained on **2005–2023** and tested on **7,415 matches from 2024 to mid-2026** that they never saw. The baseline is the rule most people would use: pick the higher-ranked player.

| Model | Test accuracy | Log loss | Brier score |
|---|---|---|---|
| Higher-ranked player wins (baseline) | 64.0% | – | – |
| KDE baseline (statistical, no training) | 63.9% | 0.637 | 0.223 |
| Logistic regression | 64.7% | 0.627 | 0.219 |
| XGBoost | 65.1% | 0.621 | 0.216 |
| **LightGBM** | **65.2%** | **0.621** | **0.217** |

Ranking already captures most of what predicts a tennis match, so beating it is hard; the gradient-boosted models add a little over a point by combining it with surface form, head-to-head and serve stats. Log loss and Brier score measure how well-calibrated the probabilities are (lower is better; a coin flip scores 0.693 and 0.25).

## How it works

```mermaid
flowchart LR
    CSV[(ATP matches<br/>2000–2026)] --> Load[Load & order<br/>by date and round]
    Load --> Walk[Walk matches<br/>chronologically]
    Walk -- features from<br/>earlier matches only --> DS[Training set]
    Walk -- then record result --> Store[(Player history<br/>store)]
    DS --> Train[Train on 2005–2023<br/>test on 2024–2026]
    Train --> Models[Logistic · XGBoost<br/>LightGBM · KDE]
    Store --> API[FastAPI]
    Models --> API
    API --> UI[React + TypeScript]
```

**Features.** For each match, each player gets a profile on that surface built from their previous 120 matches there, weighted so that a match six months ago counts half as much as one today:

| Feature | What it captures |
|---|---|
| KDE win probability | A kernel density estimate over the player's game margins (games won minus lost); the probability mass above zero. Smoother than a raw win rate and sensitive to how convincingly they win. |
| Weighted win rate | Recency-weighted share of matches won on the surface |
| Ranking difference | Normalized gap in ATP ranking at the time of the match |
| Head-to-head | Share of earlier meetings won |
| Serve rates | Aces, double faults and first serves in, per service point |
| Experience | Number of matches on the surface |

Most features are player 1 minus player 2, so swapping the players flips the features rather than producing a different matchup.

## Design decisions

**No look-ahead.** Matches are processed in date order, and each match's features are computed *before* it is added to the history, so a prediction never uses its own result or anything later. Every match in a tournament carries the tournament's start date, so rounds are ordered explicitly (a final can't see its semifinal results "from the future" the wrong way round). Tests pin this behavior down.

**Evaluate on the future, not a random split.** Shuffled cross-validation lets a model train on 2023 and test on 2019, which overstates accuracy for something meant to predict upcoming matches. Here the last three seasons are held out entirely.

**One random orientation per match.** The data lists the winner first. Instead of training on each match twice (once from each side), each match is randomly assigned to "player 1 wins" or "player 2 wins". Mirrored duplicates would land on both sides of a split and leak the answer.

**Closed-form KDE.** For Gaussian kernels, P(margin > 0) is Σ wᵢ · Φ(mᵢ / h), so there's no need to evaluate the density on a grid. Bandwidth uses Scott's rule with the effective sample size of the recency weights. A test checks the closed form against numerical integration.

**Training and serving share one code path.** The API builds features from the same history store the training loop produced, so live predictions see exactly what the models saw during training. After evaluation, models are refit on all seasons for serving.

## Run it

Trained models are committed, so the app works right after cloning.

**With Docker:**

```bash
docker compose up --build
```

**Without Docker** (Python 3.11 and Node 20):

```bash
./scripts/setup.sh
cd backend && .venv/bin/uvicorn app.main:app --reload   # terminal 1
cd frontend && npm run dev                               # terminal 2
```

Open http://localhost:5173. You can link straight to a matchup, e.g. `/?p1=206173&p2=207989&surface=Clay`.

**Retrain** (about 15 seconds):

```bash
cd backend && .venv/bin/python -m app.ml.training.train
```

This rebuilds the features, prints held-out metrics, and writes the models, `scores.json` and the player history store to `backend/ml_models/`.

**Optional:** set `NEWSAPI_KEY` in `backend/.env` to show recent news sentiment for each player (VADER over newsapi.org headlines). It's displayed for context only; the models don't use it, since there's no historical news to train on.

## Tests

```bash
cd backend && .venv/bin/pytest
```

28 tests cover score parsing, the closed-form KDE, recency weighting, feature symmetry, the no-look-ahead guarantee, surface separation, head-to-head counting, title counting, and the API (including input validation). GitHub Actions runs the tests and the frontend build on every push.

## API

| Endpoint | Description |
|---|---|
| `GET /api/players/?q=sinner` | Search active players by name (accent-insensitive), best-ranked first |
| `POST /api/predictions/` | `{player1_id, player2_id, surface, model_ids?}` → profiles, head-to-head, model inputs and predictions |
| `GET /api/models/` | Available models with their held-out test metrics |
| `GET /api/models/scores` | Full evaluation summary from the last training run |

Interactive docs at http://localhost:8000/docs.

## Project structure

```
backend/
  app/
    api/routes/          players, predictions, models
    ml/data.py           loading, score parsing, round ordering
    ml/features/         surface profiles, KDE, history store
    ml/models/           KDE baseline and trained-model wrappers
    ml/training/         chronological dataset builder and training script
  data/                  ATP match CSVs, 2000 to June 2026 (see license below)
  ml_models/             trained models, scores, player history store
  tests/
frontend/src/
  components/            player picker and comparison, head-to-head, predictions, accuracy chart
  pages/PredictPage.tsx
```

## Limitations and next steps

- **Data ends at Roland Garros 2026**, the latest snapshot of the dataset. Rankings and form are as of each player's last match in it. A live results feed would keep predictions current.
- **Elo ratings** are a strong signal in the tennis-prediction literature and would be a natural next feature, alongside fatigue (matches in the last 14 days) and tournament level.
- **Calibration plots** and a comparison against bookmaker odds would show how trustworthy the probabilities are, not just how often the favorite wins.

## Data and license

Match data is from [Jeff Sackmann / Tennis Abstract](http://www.tennisabstract.com/), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); that license applies to `backend/data/`. The code is [MIT licensed](LICENSE).
