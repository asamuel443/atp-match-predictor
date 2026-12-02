from abc import ABC, abstractmethod
import numpy as np


class BaseMatchPredictor(ABC):
    name: str
    description: str

    @abstractmethod
    def predict_proba(self, features: np.ndarray) -> float:
        """Return P(player1 wins) given feature vector."""

    def predict(self, features: np.ndarray) -> dict:
        p1_prob = float(np.clip(self.predict_proba(features), 0.01, 0.99))
        return {
            "model": self.name,
            "p1_win_probability": round(p1_prob, 4),
            "p2_win_probability": round(1 - p1_prob, 4),
        }
