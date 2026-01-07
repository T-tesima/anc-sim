from __future__ import annotations
import numpy as np

def distance(p: tuple[float, float], q: tuple[float, float]) -> float:
    px, py = p
    qx, qy = q
    return float(np.hypot(px - qx, py - qy))
