"""Train-only confidence calibration for the experimental sequence SEED arm."""
import math

import numpy as np


def confidence_betas(confidences, betas=(1.1, 0.8, 0.6, 0.4)):
    if not confidences or len(betas) < 1:
        raise ValueError('Nonempty confidences and beta groups required')
    if not all(math.isfinite(v) for v in confidences.values()):
        raise ValueError('Nonfinite confidence')
    if not all(math.isfinite(v) and v >= 0 for v in betas):
        raise ValueError('Invalid beta')
    cuts = np.quantile(list(confidences.values()), np.linspace(0, 1, len(betas) + 1)[1:-1])
    result = {key: float(betas[int(np.searchsorted(cuts, value))])
              for key, value in confidences.items()}
    return result, cuts.tolist()
