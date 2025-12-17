
"""Deterministic seeding helper."""
import os, random, numpy as np

def set_all_seeds(seed: int = 42, deterministic_torch: bool = True):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch
        import torch.backends.cudnn as cudnn
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            cudnn.deterministic = True
            cudnn.benchmark = False
    except Exception:
        # Torch not installed; continue with numpy/python seeds only
        pass
