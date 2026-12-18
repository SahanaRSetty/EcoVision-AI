"""Training callbacks for EcoVision AI."""

from __future__ import annotations


class EarlyStopping:
    """Stop training when a monitored validation metric stops improving."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        mode: str = "max",
    ) -> None:
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: float | None = None
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, current_score: float) -> bool:
        """Update state with current_score. Returns True if this is a new best."""
        if self.best_score is None:
            self.best_score = current_score
            self.counter = 0
            return True

        improved = (
            current_score > self.best_score + self.min_delta
            if self.mode == "max"
            else current_score < self.best_score - self.min_delta
        )

        if improved:
            self.best_score = current_score
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False
