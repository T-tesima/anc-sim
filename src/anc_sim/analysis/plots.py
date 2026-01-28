from __future__ import annotations
from typing import Optional, Dict, Any, Tuple, List
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from anc_sim.analysis.rms import frame_rms
from anc_sim.analysis.spectrum import welch_psd


def _frames_pos_index(pos_index: np.ndarray, t: np.ndarray, fs: int) -> np.ndarray:
    """sample-wise pos_index を frame 時刻 t に対応づける（nearest sample）"""
    if pos_index is None:
        raise ValueError("pos_index is None")
    idx = np.clip((t * fs).round().astype(int), 0, len(pos_index) - 1)
    return pos_index[idx]


def _find_segments(pos_f: np.ndarray) -> List[Tuple[int, int, int]]:
    """
    pos_f: frame-wise position index (len=T)
    Returns list of (seg_start_frame, seg_end_frame_exclusive, k)
    """
    T = len(pos_f)
    if T == 0:
        return []
    segs: List[Tuple[int, int, int]] = []
    s = 0
    cur = int(pos_f[0])
    for i in range(1, T):
        if int(pos_f[i]) != cur:
            segs.append((s, i, cur))
            s = i
            cur = int(pos_f[i])
    segs.append((s, T, cur))
    return segs


def _estimate_final_level_db(level_db: np.ndarray, s: int, e: int, t: np.ndarray, tail_seconds: float) -> float:
    """区間末尾 tail_seconds の中央値を final とする"""
    if e <= s:
        return float(level_db[s])
    t_end = float(t[e - 1])
    t0 = t_end - float(tail_seconds)
    j0 = int(np.searchsorted(t, t0, side="left"))
    j0 = max(j0, s)
    if j0 >= e:
        j0 = max(s, e - 1)
    return float(np.median(level_db[j0:e]))


def _detect_convergence_A(
    level_db: np.ndarray,
    t: np.ndarray,
    s: int,
    e: int,
    final_db: float,
    delta_db: float,
    hold_seconds: float,
) -> Optional[int]:
    """
    A: final±delta_db に hold_seconds 連続滞在したら収束
    Returns convergence frame index (inclusive) or None if not converged within segment.
    """
    if e - s <= 1:
        return s

    # frame間隔（一定hop想定だが、念のため t から推定）
    dt = float(np.median(np.diff(t))) if len(t) >= 2 else 0.02
    need = max(1, int(np.ceil(float(hold_seconds) / max(dt, 1e-9))))

    band_ok = np.abs(level_db[s:e] - final_db) <= float(delta_db)

    # 連続 True が need 続く最初の位置を探す
    run = 0
    for i in range(s, e):
        if band_ok[i - s]:
            run += 1
            if run >= need:
                # “need 連続”の最後のフレームを convergence と定義
                return i
        else:
            run = 0
    return None


def evaluate_and_plot(
    d: np.ndarray,
    e: np.ndarray,
    fs: int,
    title_prefix: str = "",
    *,
    # ★追加（任意）：切替実験用
    pos_index: Optional[np.ndarray] = None,   # sample-wise
    pos_list: Optional[np.ndarray] = None,    # shape (K,2) or list-like
    # ★収束判定(A)パラメータ（任意）
    delta_db: float = 1.0,
    hold_seconds: float = 1.0,
    tail_seconds: float = 5.0,
    summary_path: Optional[Path] = None,
) -> dict:
    # --- learning curves (RMS over time) ---
    rms_d, t = frame_rms(d, fs)
    rms_e, _ = frame_rms(e, fs)

    rms_d_db = 20 * np.log10(rms_d + 1e-18)
    rms_e_db = 20 * np.log10(rms_e + 1e-18)

    # =========================================================
    # 1) RMS convergence (dB) + (optional) shading until converged
    # =========================================================
    plt.figure()
    plt.plot(t, rms_d_db, label="before: RMS(d) [dB]")
    plt.plot(t, rms_e_db, label="after:  RMS(e) [dB]")

    # --- optional: position legend + shading ---
    conv_info: Dict[str, Any] = {}
    if pos_index is not None:
        pos_f = _frames_pos_index(pos_index, t, fs)  # frame-wise pos index
        segs = _find_segments(pos_f)

        # legend: show positions array (requested)
        if pos_list is not None:
            pos_arr = np.asarray(pos_list, dtype=float)
            # 凡例に入れるためのダミー（見えない線）
            plt.plot([], [], " ", label=f"positions: {pos_arr.tolist()}")

        conv_frames: List[Optional[int]] = []
        finals_db: List[float] = []
        seg_meta: List[Dict[str, Any]] = []

        for (s, e_end, k) in segs:
            final_db = _estimate_final_level_db(rms_e_db, s, e_end, t, tail_seconds=tail_seconds)
            c = _detect_convergence_A(
                rms_e_db, t, s, e_end, final_db=final_db,
                delta_db=delta_db, hold_seconds=hold_seconds,
            )
            conv_frames.append(c)
            finals_db.append(final_db)

            # shading: segment start -> convergence (or segment end if None)
            x0 = float(t[s])
            x1 = float(t[c]) if c is not None else float(t[e_end - 1])
            plt.axvspan(x0, x1, alpha=0.15)  # 色は指定しない（matplotlib default cycle）

            seg_meta.append({
                "seg_start_frame": s,
                "seg_end_frame": e_end,
                "pos_k": int(k),
                "t_start": float(t[s]),
                "t_end": float(t[e_end - 1]),
                "final_db": float(final_db),
                "converged_t": float(t[c]) if c is not None else None,
            })

        conv_info = {
            "segments": seg_meta,
            "finals_db": np.array(finals_db, dtype=float),
            "converged_frame": np.array([-1 if c is None else int(c) for c in conv_frames], dtype=np.int64),
            "converged_time": np.array([np.nan if c is None else float(t[c]) for c in conv_frames], dtype=float),
        }

    plt.xlabel("Time [s]")
    plt.ylabel("Level [dB]")
    plt.title(f"{title_prefix} Convergence (RMS over time)")
    plt.grid(True)
    plt.legend()

    # =========================================================
    # 2) Time-varying attenuation (negative is good) + shading
    # =========================================================
    att_db_t = 20 * np.log10((rms_e + 1e-18) / (rms_d + 1e-18))
    plt.figure()
    plt.plot(t, att_db_t, label="Attenuation [dB] (e vs d)")
    plt.axhline(0, color="k", lw=1)
    plt.xlabel("Time [s]")
    plt.ylabel("Attenuation [dB] (e vs d)")
    plt.title(f"{title_prefix} Time-varying Attenuation (negative is good)")
    plt.grid(True)

    # ★Figure2にも positions を凡例表示
    if pos_list is not None:
        pos_arr = np.asarray(pos_list, dtype=float)
        plt.plot([], [], " ", label=f"positions: {pos_arr.tolist()}")

    if pos_index is not None:
        # 同じセグメント・収束時間で shading（見やすさ目的）
        pos_f = _frames_pos_index(pos_index, t, fs)
        segs = _find_segments(pos_f)
        conv_t_arr = conv_info.get("converged_time", None) if isinstance(conv_info, dict) else None
        for i, (s, e_end, _k) in enumerate(segs):
            x0 = float(t[s])
            if isinstance(conv_t_arr, np.ndarray) and i < len(conv_t_arr) and np.isfinite(conv_t_arr[i]):
                x1 = float(conv_t_arr[i])
            else:
                x1 = float(t[e_end - 1])
            plt.axvspan(x0, x1, alpha=0.12)

    # ★凡例を出す（Figure2は元々legend無しだった）
    plt.legend()

    # =========================================================
    # --- Welch PSD ---
    # =========================================================
    f_d, Pxx_d = welch_psd(d, fs)
    f_e, Pxx_e = welch_psd(e, fs)

    L_d = 10 * np.log10(Pxx_d + 1e-30)
    L_e = 10 * np.log10(Pxx_e + 1e-30)

    # 3) PSD before vs after
    plt.figure()
    plt.semilogx(f_d, L_d, label="before: d (primary)", alpha=0.8)
    plt.semilogx(f_e, L_e, label="after:  e (error)", alpha=0.8)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Level [dB]")
    plt.title(f"{title_prefix} PSD (Welch) before vs after")
    plt.grid(True, which="both")
    plt.legend()

    # 4) PSD difference (e - d)
    L_diff = L_e - L_d
    plt.figure()
    plt.semilogx(f_d, L_diff)
    plt.axhline(0, color="k", lw=1)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("ΔLevel [dB] (e - d)")
    plt.title(f"{title_prefix} PSD Difference (Welch) (negative is good)")
    plt.grid(True, which="both")

    # --- broadband attenuation (whole signal) ---
    def _rms(v: np.ndarray) -> float:
        return float(np.sqrt(np.mean(v**2) + 1e-18))

    att_db_bb = 20 * np.log10(_rms(e) / _rms(d))
    print(f"Broadband attenuation (e vs d): {att_db_bb:.2f} dB (negative is good)")

    # =========================================================
    # --- comment-style summary (positions / convergence / attenuation) ---
    # =========================================================
    summary_lines = []
    if pos_list is not None:
        pos_arr = np.asarray(pos_list, dtype=float)
        line = f"# positions: {pos_arr.tolist()}"
        summary_lines.append(line)
        print(line)
        if conv_info and isinstance(conv_info, dict):
            segs = conv_info.get("segments", [])
            for seg in segs:
                k = int(seg.get("pos_k", -1))
                t_start = float(seg.get("t_start", 0.0))
                t_end = float(seg.get("t_end", 0.0))
                t_conv = seg.get("converged_t", None)

                if t_conv is None:
                    t_conv_str = "N/A"
                    att_10s_str = "N/A"
                else:
                    t_conv = float(t_conv)
                    t_conv_str = f"{t_conv - t_start:.3f}s"
                    t0 = t_conv
                    t1 = min(t_conv + 10.0, t_end)
                    idx = np.where((t >= t0) & (t < t1))[0]
                    if len(idx) == 0:
                        att_10s_str = "N/A"
                    else:
                        att_10s = float(np.mean(att_db_t[idx]))
                        att_10s_str = f"{att_10s:.2f} dB"

                if 0 <= k < len(pos_arr):
                    pos_k = [float(pos_arr[k][0]), float(pos_arr[k][1])]
                else:
                    pos_k = None
                line = f"# pos[{k}]={pos_k} t_to_converge={t_conv_str} att_10s_after={att_10s_str}"
                summary_lines.append(line)
                print(line)

        if summary_path is not None and summary_lines:
            with summary_path.open("w", encoding="utf-8") as f:
                for line in summary_lines:
                    f.write(f"{line}\n")

    out = {
        "att_db_time": att_db_t,
        "t_time": t,
        "f_psd": f_d,
        "L_d": L_d,
        "L_e": L_e,
        "L_diff": L_diff,
        "att_db_broadband": att_db_bb,
        "summary_lines": summary_lines,
    }
    if conv_info:
        out["convergence"] = conv_info
        out["convergence_params"] = {
            "delta_db": float(delta_db),
            "hold_seconds": float(hold_seconds),
            "tail_seconds": float(tail_seconds),
        }
    return out
