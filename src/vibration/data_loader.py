"""Read vibration CSV without changing raw observations."""
from pathlib import Path
import pandas as pd

def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(path))

def audit_columns(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({'dtype': df.dtypes.astype(str), 'missing': df.isna().sum(), 'unique': df.nunique(dropna=True)})
