from .neural import NFWrapper
from .gbm import LGBMWrapper

def load_model(name: str, **kwargs):
    name = name.lower()
    if name in ["nhits","nbeats","patchtst"]:
        return NFWrapper(arch=name, **kwargs)
    if name in ["lgbm","lightgbm","gbm"]:
        return LGBMWrapper(**kwargs)
    raise ValueError(f"Unknown model: {name}")