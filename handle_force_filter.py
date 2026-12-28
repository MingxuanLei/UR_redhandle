"""Offline only. Never replace samples in a trial file."""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt


def process(stamp, w, cutoff, median3, warnings, *, phase=None, repaired=None):
    dt = np.diff(stamp)
    if not np.isfinite(stamp).all() or np.any(dt <= 0):
        raise ValueError("robot_s 含无效值、重复或倒序，无法建立时间轴。")
    step = np.median(dt)
    hz = 1.0 / step
    breaks = np.flatnonzero(dt > 1.5 * step) + 1
    if len(breaks):
        warnings.append(f"发现 {len(breaks)} 处采样间隙，已分段滤波。")
    if not 0 <= cutoff < hz * .5:
        raise ValueError(f"截止频率需小于 {hz * .5:.2f} Hz，设为 0 可关闭低通。")
    sos = butter(2, cutoff, fs=hz, output="sos") if cutoff else None
    source = repaired if repaired is not None else w
    edges = breaks if phase is None else np.union1d(breaks, np.flatnonzero(np.diff(phase))+1)
    out = source.copy()
    short = 0
    for start, stop in zip([0, *edges], [*edges, len(w)]):
        x = source[start:stop]
        ts = stamp[start:stop]
        if median3 and len(x)>=3:
            x = median_filter(x, size=(3, 1), mode="nearest")
            # Avoid repeating an isolated endpoint in the low-pass padding.
            x[0], x[-1] = x[1], x[-2]
        if sos is not None:
            if len(x) < 11:
                short += 1
            else:
                grid = np.linspace(ts[0], ts[-1], len(ts))
                # Resample jittered segments only within their own endpoints.
                fs = (len(ts) - 1) / (ts[-1] - ts[0])
                if cutoff >= fs / 2:
                    raise ValueError("局部采样频率过低，请下调截止频率。")
                coeff = sos if np.isclose(fs, hz) else butter(2, cutoff, fs=fs, output="sos")
                uniform = np.column_stack([np.interp(grid, ts, y) for y in x.T])
                filtered = sosfiltfilt(coeff, uniform, axis=0)
                x = np.column_stack([np.interp(ts, grid, y) for y in filtered.T])
        out[start:stop] = x
    if short:
        warnings.append(f"{short} 个短片段不足 11 点，跳过低通。")
    mag = np.linalg.norm(w[:, :3], axis=1)
    high = mag > 8.0
    isolated = high & ~np.r_[False, high[:-1]] & ~np.r_[high[1:], False]
    quality = dict(hz=float(hz), gaps=len(breaks), dt_max_ms=float(dt.max()*1000),
                   over_8N=int(high.sum()), isolated_over_8N=int(isolated.sum()),
                   modulo_102_4ms_in_window=int(np.sum(high & np.isin(
                       np.rint(stamp * 10000).astype(np.int64) % 1024, np.arange(716, 757)))))
    return out, quality, isolated
