"""Conservative audio features; no insect labels or trained model."""
import numpy as np
from scipy.signal import welch
from scipy.io import wavfile


def read_audio(path, channel=None):
    fs, raw = wavfile.read(path)
    if raw.ndim == 2:
        if channel is None:
            raise ValueError('Specify channel explicitly for multichannel audio')
        raw = raw[:, channel]
    if raw.dtype.kind == 'u':
        mid = (np.iinfo(raw.dtype).max + 1) / 2
        x = (raw.astype(float) - mid) / mid
    elif raw.dtype.kind == 'i':
        x = raw.astype(float) / (2 ** (raw.dtype.itemsize * 8 - 1))
    else:
        x = raw.astype(float)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError('Empty or nonfinite audio')
    return fs, x


def segment(x, fs, seconds=1.0, hop_seconds=1.0):
    n, hop = round(fs * seconds), round(fs * hop_seconds)
    if n < 2 or hop < 1:
        raise ValueError('Invalid window or hop')
    for start in range(0, len(x)-n+1, hop):
        yield start/fs, x[start:start+n]


def features(x, fs):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 2 or fs <= 0 or not np.isfinite(x).all():
        raise ValueError('Expected finite mono signal and positive rate')
    centered = x - x.mean()
    f, p = welch(centered, fs=fs, nperseg=min(4096, len(x)))
    total = p.sum()
    return {'rms': float(np.sqrt(np.mean(centered**2))),
            'peak': float(np.max(np.abs(centered))),
            'dc_offset': float(x.mean()),
            'clipped_fraction': float(np.mean(np.abs(x) >= 0.999)),
            'dominant_hz': float(f[np.argmax(p)]) if total > 0 else np.nan,
            'centroid_hz': float(np.dot(f,p)/total) if total > 0 else np.nan,
            'bandwidth_hz': float(np.sqrt(np.dot((f-np.dot(f,p)/total)**2,p)/total)) if total > 0 else np.nan}
