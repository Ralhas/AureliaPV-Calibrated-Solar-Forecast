import numpy as np
import random
import pandas as pd

def enforce_monotonic_quantiles(qdict: dict):
    """Ensure q's are non-decreasing pointwise by isotonic-like adjustment.
    qdict: {level(float): pd.Series}
    Returns a new dict with adjusted series.
    """
    levels = sorted(qdict.keys())
    Q = np.vstack([qdict[q].values for q in levels])  # shape (K, n)
    # cumulative maximum across quantiles to enforce non-decreasing
    for i in range(1, len(levels)):
        Q[i] = np.maximum(Q[i], Q[i-1])
    # also ensure upper bounds >= lower bounds at each step
    return {q: pd.Series(Q[i], index=qdict[levels[0]].index, name=f"q{q}") for i, q in enumerate(levels)}

def winkler_interval_score(y: pd.Series, qlo: pd.Series, qhi: pd.Series, alpha=0.2):
    """Winkler score for (1-alpha) interval; lower is better."""
    yv = y.values; lo = qlo.values; hi = qhi.values
    width = hi - lo
    below = (yv < lo).astype(float)
    above = (yv > hi).astype(float)
    penalty = (2/alpha)*(lo - yv)*below + (2/alpha)*(yv - hi)*above
    return float(np.mean(width + penalty))

def set_global_seeds(seed=42):
    try:
        import numpy as np; np.random.seed(seed)
    except Exception:
        pass
    try:
        import random; random.seed(seed)
    except Exception:
        pass
    try:
        import torch; torch.manual_seed(seed); 
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except Exception:
        pass