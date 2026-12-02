#!/usr/bin/env bash
# Local setup without Docker. Trained models are committed, so training is optional.
set -e
cd "$(dirname "$0")/.."

echo "[1/2] Python dependencies"
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt

echo "[2/2] Node dependencies"
(cd frontend && npm ci)

cat <<'MSG'

Setup complete. In two terminals:
  cd backend && .venv/bin/uvicorn app.main:app --reload
  cd frontend && npm run dev
Then open http://localhost:5173

To retrain (about 15 seconds):
  cd backend && .venv/bin/python -m app.ml.training.train
MSG
