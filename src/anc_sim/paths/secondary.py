from __future__ import annotations
import numpy as np
from anc_sim.dsp.fractional_delay import lagrange_frac_delay_taps
from anc_sim.config_schema import SecondaryPathConfig

def make_secondary_ir(fs: int, cfg: SecondaryPathConfig) -> np.ndarray:
    """
    S(z): control spk -> error mic
    - acoustic delay from d_SE
    - implementation delay (ms)
    - mild LP
    - tiny ring/resonance bump
    """
    c = 343.0
    acoustic_delay = cfg.d_SE / c * fs
    impl_delay_samples = int(round(cfg.impl_delay_ms * 1e-3 * fs))
    total_delay = acoustic_delay + impl_delay_samples

    L = int(cfg.L)
    ir = np.zeros(L, dtype=np.float64)

    d_int = int(np.floor(total_delay))
    d_frac = float(total_delay - d_int)
    h_fd = lagrange_frac_delay_taps(d_frac, M=8)
    if d_int + len(h_fd) <= L:
        ir[d_int:d_int + len(h_fd)] += h_fd

    # soft LP
    lp_len = max(5, int(cfg.lp_ms * 1e-3 * fs))
    lp = np.hanning(lp_len).astype(np.float64)
    lp /= (lp.sum() + 1e-12)
    ir = np.convolve(ir, lp, mode="same")

    # tiny ring
    ring = np.zeros(L, dtype=np.float64)
    k0 = min(L - 1, d_int + int(cfg.ring.offset_samples))
    if k0 + int(cfg.ring.length) < L:
        ring[k0:k0 + int(cfg.ring.length)] = np.hanning(int(cfg.ring.length)) * float(cfg.ring.gain)
        ir += ring

    return 0.8 * ir
