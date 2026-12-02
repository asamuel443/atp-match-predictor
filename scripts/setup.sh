#!/usr/bin/env bash
set -e

echo "=== ATP Tennis Predictor Setup ==="

# Backend
echo "\n[1/3] Installing Python dependencies..."
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Copy env file
if [ ! -f .env ]; then
  cp .env.example .env
  echo "  Created backend/.env — add your API keys before running"
fi

# Frontend
echo "\n[2/3] Installing Node dependencies..."
cd ../frontend
npm install

# Training note
echo "\n[3/3] To train models, run:"
echo "  cd backend && source .venv/bin/activate"
echo "  python -m app.ml.training.train"
echo ""
echo "=== Setup complete ==="
echo "Start backend:  cd backend && uvicorn app.main:app --reload"
echo "Start frontend: cd frontend && npm run dev"
