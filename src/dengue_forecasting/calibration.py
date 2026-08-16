from __future__ import annotations

import math
import numpy as np


def logit_transform(probabilities):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def threshold_for_sensitivity(y_true, probabilities, target: float = 0.90) -> float:
    y_true = np.asarray(y_true).astype(int)
    positive_scores = np.sort(np.asarray(probabilities)[y_true == 1])[::-1]
    if len(positive_scores) == 0:
        raise ValueError("Cannot select a sensitivity threshold without positive examples")
    rank = max(1, int(math.ceil(target * len(positive_scores))))
    return float(positive_scores[rank - 1] - 1e-12)
