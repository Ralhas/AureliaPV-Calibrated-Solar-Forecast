"""Docstring intentionally concise for maintainability."""
 
    e = y - yq
    return float(np.mean(np.maximum(q*e, (q-1)*e)))

@dataclass
class HourlyQuantileBaseline:
    quantiles: List[float]
    lookup: dict = None
    def fit(self, timestamps, y)->None:
        ts = pd.to_datetime(timestamps, utc=True)
        df = pd.DataFrame({"h": ts.dt.hour, "y": y})
        self.lookup = {h: {q: float(np.quantile(g["y"], q)) for q in self.quantiles} for h, g in df.groupby("h")}
        for h in range(24):
            if h not in self.lookup:
                self.lookup[h] = {q: float(np.quantile(df['y'], q)) for q in self.quantiles}
        return self
    def predict(self, timestamps)->None:
        ts = pd.to_datetime(timestamps, utc=True)
        h = ts.dt.hour.values
        return {q: np.array([self.lookup[int(hh)][q] for hh in h], float) for q in self.quantiles}
