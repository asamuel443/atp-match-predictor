# ATP Match Predictor

**Compare any two ATP players and predict who wins on hard, clay or grass.** Pick two players by name and get their profiles, surface records, recent form, interactive charts of their careers, full head-to-head history, the latest headlines with injury alerts, plus win probabilities from five models that each explain their reasoning. Trained on over 25 years of matches, through Roland Garros 2026.

[![CI](https://github.com/asamuel443/atp-match-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/asamuel443/atp-match-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776ab)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![React](https://img.shields.io/badge/React-18-61dafb)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Sinner vs Alcaraz on clay: player profiles, surface records, recent form and model predictions](docs/screenshot.png)

**Interactive performance charts:** Elo rating (overall or by surface), ATP ranking and season win %, with hover tooltips, time ranges and drag-to-zoom.

![Elo rating over time for Sinner and Alcaraz](docs/performance.png)

<details>
<summary>Full page: charts, news, head-to-head history, model explanations and accuracy</summary>

![Full results page](docs/full-page.png)

</details>

## Results

Models are trained on **2005–2023** and tested on **7,415 matches from 2024 to mid-2026** that they never saw. The baseline is the rule most people would use: pick the higher-ranked player.

| Model | Test accuracy | Log loss | Brier score |
|---|---|---|---|
| Higher-ranked player wins (baseline) | 64.0% | – | – |
| KDE baseline (statistical, no training) | 64.9% | 0.635 | 0.222 |
| Elo rating (no training) | 65.4% | 0.612 | 0.212 |
| Logistic regression | 66.1% | **0.606** | **0.210** |
| **XGBoost** | **66.2%** | 0.607 | **0.210** |
| LightGBM | 66.0% | 0.607 | **0.210** |

Ranking already captures most of what predicts a tennis match, so beating it is hard. The trained models add about **2 points** by combining ranking with Elo, surface form, head-to-head and serve stats. Logistic regression keeps pace with the tree models: once Elo is a feature, the signal is close to linear. Log loss and Brier score measure how well-calibrated the probabilities are (lower is better; a coin flip scores 0.693 and 0.25).

When the models are confident they're usually right: for the 18% of matches where logistic regression gave the favorite 80% or more, the favorite won 85% of the time.

**What moved the needle**, measured on the same held-out matches:

| Change | Best test accuracy |
|---|---|
| Surface form, KDE, ranking, head-to-head, serve stats | 65.2% |
| + Elo ratings from tour matches | 65.1% (better log loss, same accuracy) |
| + Challenger and qualifying matches as history for Elo and form | **66.2%** |
| + Match fitness (days since last match, matches in last 2 weeks) | 66.2% (log loss 0.609 → 0.606) |

Most players outside the top 100 play mainly Challengers, so tour-only data leaves their ratings thin. Feeding lower-level results into the ratings, while still training and testing only on tour matches, was the single biggest gain.

## How it works

```mermaid
flowchart LR
    CSV[(Tour, Challenger and<br/>qualifying matches<br/>2000–2026)] --> Load[Load & order<br/>by date and round]
    Load --> Walk[Walk matches<br/>chronologically]
    Walk -- features from<br/>earlier matches only --> DS[Training set]
    Walk -- then record result --> Store[(Player history<br/>store)]
    DS --> Train[Train on 2005–2023<br/>test on 2024–2026]
    Train --> Models[Logistic · XGBoost<br/>LightGBM · Elo · KDE]
    Store --> API[FastAPI]
    Models --> API
    News[(Google News RSS<br/>→ SQLite FTS5)] --> API
    API --> UI[React + TypeScript]
```

**Features.** For each match, each player gets a profile on that surface built from their previous 120 matches there, weighted so that a match six months ago counts half as much as one today:

| Feature | What it captures |
|---|---|
| KDE win probability | A kernel density estimate over the player's game margins (games won minus lost); the probability mass above zero. Smoother than a raw win rate and sensitive to how convincingly they win. |
| Weighted win rate | Recency-weighted share of matches won on the surface |
| Elo ratings | Overall and surface Elo (FiveThirtyEight's K-factor, which shrinks with experience), plus their blended win probability. The surface rating phases in over a player's first 10 matches on that surface. |
| Ranking difference | Normalized gap in ATP ranking at the time of the match |
| Head-to-head | Share of earlier meetings won |
| Serve rates | Aces, double faults and first serves in, per service point |
| Experience | Number of matches on the surface |
| Match fitness | Days since the player's last match (any level) and matches in the last two weeks |

Most features are player 1 minus player 2, so swapping the players flips the features rather than producing a different matchup.

## Design decisions

**No look-ahead.** Matches are processed in date order, and each match's features are computed *before* it is added to the history, so a prediction never uses its own result or anything later. Every match in a tournament carries the tournament's start date, so rounds are ordered explicitly (a final can't see its semifinal results "from the future" the wrong way round). Tests pin this behavior down.

**Evaluate on the future, not a random split.** Shuffled cross-validation lets a model train on 2023 and test on 2019, which overstates accuracy for something meant to predict upcoming matches. Here the last three seasons are held out entirely.

**One random orientation per match.** The data lists the winner first. Instead of training on each match twice (once from each side), each match is randomly assigned to "player 1 wins" or "player 2 wins". Mirrored duplicates would land on both sides of a split and leak the answer.

**Closed-form KDE.** For Gaussian kernels, P(margin > 0) is Σ wᵢ · Φ(mᵢ / h), so there's no need to evaluate the density on a grid. Bandwidth uses Scott's rule with the effective sample size of the recency weights. A test checks the closed form against numerical integration.

**Lower-level matches as history, not as test cases.** Challenger and tour-qualifying results (186,000 matches) update Elo, surface form and head-to-head, but training and test rows are tour-level only, so accuracy stays comparable with the tour-only version. Player cards and the head-to-head panel also show tour-level results only.

**Injuries: model what can be validated, show what can't.** There's no archive of injury news for past matches, so a news-based injury feature couldn't be trained or tested. The match data does carry injury proxies for every match since 2000, so those were tested directly on the held-out seasons:

| Signal | Result | Used? |
|---|---|---|
| Days since last match | For 2,210 test matches involving a player back from 2+ months out: 67.1% → 67.6% accuracy, better log loss | Yes |
| Matches in the last 2 weeks | Small positive weight (recent form, not fatigue) | Yes |
| Retired mid-match or gave a walkover recently | Near-zero learned weight; slightly worse right after withdrawals (many are precautionary) | No: shown on the player card instead |

Live injury news is surfaced as an alert next to the predictions. Headlines only count as an injury for a player when the injury word sits next to their name, so "Sinner withdraws as Medvedev joins…" doesn't flag Medvedev.

**Every prediction explains itself.** Each model reports how much every feature pushed it toward each player, in log-odds: TreeSHAP contributions for XGBoost and LightGBM, coefficient × standardized value for logistic regression, and the formula's own terms for the KDE and Elo models. Features are grouped into readable factors (Elo, surface form, ranking, head-to-head, serve, experience, fitness) and described with the real numbers, e.g. *"Favors Daniil Medvedev at 56%. Biggest reason: Elo rating (clay-adjusted 2147 vs 2218). Working for Ben Shelton: ATP ranking (#5 vs #8)."*

**Tuning never touches the test set.** Elo's K-factor and surface weight were picked on 2019–2023 validation seasons. The 2024–2026 test seasons were only scored once settings were fixed.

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

**Retrain** (about 25 seconds):

```bash
cd backend && .venv/bin/python -m app.ml.training.train
```

This rebuilds the features, prints held-out metrics, and writes the models, `scores.json` and the player history store to `backend/ml_models/`.

**News.** Each prediction shows the last 30 days of headlines per player, pulled from Google News RSS and cached in a local SQLite FTS5 full-text index (refreshed hourly, no API key). Headlines get a VADER sentiment score, and injury or withdrawal stories raise an alert. News is context only: there's no archive of news for past matches, so its effect on accuracy can't be measured, and the models never see it. Set `NEWS_ENABLED=false` in `backend/.env` to turn it off.

## Tests

```bash
cd backend && .venv/bin/pytest
```

58 tests cover score parsing, walkover and retirement handling, the closed-form KDE, recency weighting, Elo updates, fitness features, feature symmetry, the no-look-ahead guarantee, lower-level matches staying out of training rows, head-to-head and title counting, prediction explanations, career history snapshots, the news index and injury flag (with a recorded feed, no network), and the API (including input validation). GitHub Actions runs the tests and the frontend build on every push.

## API

| Endpoint | Description |
|---|---|
| `GET /api/players/?q=sinner` | Search active players by name (accent-insensitive), best-ranked first |
| `GET /api/players/{id}/history` | Monthly Elo (overall and per surface) and ranking, plus season records, for charts |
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
    data/news.py         Google News RSS → SQLite FTS5 headline index
    ml/features/         surface profiles, KDE, Elo, fitness, history store
    ml/explain.py        per-model explanations from feature contributions
    ml/models/           KDE and Elo baselines, trained-model wrappers
    ml/training/         chronological dataset builder and training script
  data/                  ATP tour, Challenger and qualifying CSVs, 2000 to June 2026 (see license below)
  ml_models/             trained models, scores, player history store
  tests/
frontend/src/
  components/            player picker and comparison, performance charts, news, head-to-head, predictions, accuracy chart
  pages/PredictPage.tsx
```

## In progress: injury modeling

Injuries are the biggest gap in any results-based model. Current work:

- **Injury what-if:** mark a player as injured or just returning, and re-run the prediction with the layoff effect the model already learned from real match data.
- **News history:** a daily job to archive headlines, so that after a season or two an injury-news feature can be trained and tested on real outcomes rather than guessed.
- **More match-data signals:** repeated retirements within a year and shrinking match lengths, evaluated on held-out seasons like the existing fitness features.

## Limitations and next steps

- **Data ends at Roland Garros 2026**, the latest snapshot of the dataset. Rankings and form are as of each player's last match in it. A live results feed would keep predictions current.
- **Slight overconfidence:** in that 80%+ group the favorite wins 85% of the time against 87% predicted, and 62% against 65% in the 60–70% group. Isotonic or Platt calibration would tighten this.
- **News as a model input** needs history: logging headlines daily would, after a season or two, give enough matches to train and test an injury-news feature properly.
- **More features:** tournament level and best-of-five vs best-of-three are natural next steps.
- **Betting odds** are the strongest public benchmark (roughly 70% accuracy is often cited); comparing against them would show how close this gets to the market.

## Data and license

Match data is from [Jeff Sackmann / Tennis Abstract](http://www.tennisabstract.com/), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); that license applies to `backend/data/`. The code is [MIT licensed](LICENSE).
