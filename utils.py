"""Shared helpers for the Kerala Flood Watch project.

Both train_model.py and app.py import from here, so the data is cleaned
exactly the same way everywhere (one source of truth).
"""

import pandas as pd

# Feature order matters: the model is trained with columns in this order,
# so predictions must be made with the same order.
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
          "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

# South-West monsoon (Edavappathi) - the season that decides Kerala's floods.
MONSOON_MONTHS = ["JUN", "JUL", "AUG", "SEP"]


def load_kerala_data(path: str = "data/kerala_rainfall.csv") -> pd.DataFrame:
    """Load and clean the Kerala rainfall dataset (IMD data, 1901-2018).

    Cleaning steps:
    1. Strip stray spaces from column names (the raw file has ' ANNUAL RAINFALL').
    2. Convert the FLOODS label from YES/NO text into 1/0 integers.
    3. Add a MONSOON column: total June-September rainfall.
    4. Sort by year so time-series charts are always in order.
    """
    df = pd.read_csv(path)

    # 1. Normalise column names: ' ANNUAL RAINFALL' -> 'ANNUAL_RAINFALL' -> 'ANNUAL'
    df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]
    if "ANNUAL_RAINFALL" in df.columns:
        df = df.rename(columns={"ANNUAL_RAINFALL": "ANNUAL"})
    if "ANNUAL" not in df.columns:  # fall back: rebuild it from the months
        df["ANNUAL"] = df[MONTHS].sum(axis=1)

    # 2. YES/NO -> 1/0 (strip spaces first: some rows contain 'YES ')
    df["FLOODS"] = (
        df["FLOODS"].astype(str).str.strip().str.upper().map({"YES": 1, "NO": 0})
    )

    # 3. Monsoon-season total
    df["MONSOON"] = df[MONSOON_MONTHS].sum(axis=1)

    # 4. Chronological order
    return df.sort_values("YEAR").reset_index(drop=True)
