from __future__ import annotations
import numpy as np
from anc_sim.dsp.fractional_delay import lagrange_frac_delay_taps

def make_air_path_ir(distance_m: float,
                     fs: int,
                     tail_ms: float = 20.0,
                     add_lp: bool = True,
                     reflections: list[tuple[float, float]] | None = None) -> np.ndarray:
    """
    Simple acoustic IR: direct path with fractional delay + optional mild LP + early reflections.
    reflections: [(extra_dist_m, gain), ...]
    """
    c = 343.0
    base_delay = distance_m / c * fs
    L = max(int(tail_ms * 1e-3 * fs), 64)
    ir = np.zeros(L, dtype=np.float64)

    # direct
    d_int = int(np.floor(base_delay))
    d_frac = float(base_delay - d_int)
    h_fd = lagrange_frac_delay_taps(d_frac, M=8)
    if d_int + len(h_fd) <= L:
        ir[d_int:d_int + len(h_fd)] += h_fd

    # soft LP
    if add_lp:
        lp_len = max(5, int(0.2e-3 * fs))
        lp = np.hanning(lp_len).astype(np.float64)
        lp /= (lp.sum() + 1e-12)
        ir = np.convolve(ir, lp, mode="same")

    # early reflections
    if reflections:
        for extra_dist, g in reflections:
            d2 = (distance_m + float(extra_dist)) / c * fs
            d2_int = int(np.floor(d2))
            d2_frac = float(d2 - d2_int)
            h2 = lagrange_frac_delay_taps(d2_frac, M=8) * float(g)
            if d2_int + len(h2) <= L:
                ir[d2_int:d2_int + len(h2)] += h2

    return 0.9 * ir
