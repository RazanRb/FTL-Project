"""Read WAV independently from vibration CSV; preserve sample values."""
from pathlib import Path
from scipy.io import wavfile

def load_wav(path: str | Path):
    return wavfile.read(Path(path))
