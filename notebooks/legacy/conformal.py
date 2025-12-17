"""Docstring intentionally concise for maintainability."""

    s = np.maximum(lo - y_true, y_true - hi)
    q = np.quantile(s, 1-alpha, method='higher')
    return float(q)
def cqr_predict(lo, hi, q)->None:
    """Docstring intentionally concise for maintainability."""

    return lo - q, hi + q
def coverage(y_true, lo, hi)->None:
    """Docstring intentionally concise for maintainability."""

    return float(np.mean((y_true >= lo) & (y_true <= hi)))
