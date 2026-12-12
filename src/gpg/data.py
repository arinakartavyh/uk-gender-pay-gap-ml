"""Loading, cleaning and feature engineering for the UK Gender Pay Gap 2025/26 data."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "uk_gpg_2025_26.csv"
EXPECTED_MD5 = "7f5ea883773c7ffb635f6ffc3bbc92f2"

TARGET = "DiffMedianHourlyPercent"
ALT_TARGET = "DiffMeanHourlyPercent"

FQ = ["FemaleLowerQuartile", "FemaleLowerMiddleQuartile", "FemaleUpperMiddleQuartile", "FemaleTopQuartile"]
MQ = ["MaleLowerQuartile", "MaleLowerMiddleQuartile", "MaleUpperMiddleQuartile", "MaleTopQuartile"]
BONUS_SHARE = ["MaleBonusPercent", "FemaleBonusPercent"]
SIZE_ORDER = ["Less than 250", "250 to 499", "500 to 999", "1000 to 4999", "5000 to 19,999", "20,000 or more"]

# SIC 2007 sections by the first two digits of the code
SECTION_RANGES = [("A", 1, 3), ("B", 5, 9), ("C", 10, 33), ("D", 35, 35), ("E", 36, 39), ("F", 41, 43),
                  ("G", 45, 47), ("H", 49, 53), ("I", 55, 56), ("J", 58, 63), ("K", 64, 66), ("L", 68, 68),
                  ("M", 69, 75), ("N", 77, 82), ("O", 84, 84), ("P", 85, 85), ("Q", 86, 88), ("R", 90, 93),
                  ("S", 94, 96), ("T", 97, 98), ("U", 99, 99)]
SIC_COLS = [f"SIC_{s}" for s, _, _ in SECTION_RANGES] + ["SIC_PublicMarker", "SIC_Missing"]

# Columns that identify a report's figures; identical rows are joint reports of company groups
FIGURE_COLS = [ALT_TARGET, TARGET, "DiffMeanBonusPercent", "DiffMedianBonusPercent"] + BONUS_SHARE + FQ

# Engineered features (all computed row-wise from the same report, no target information)
ENGINEERED = ["FemaleShare", "QuartileSlope", "QuartileCurvature", "FemaleShareAbove", "BonusGap", "MinorityShare"]

BASE_FEATURES = FQ + BONUS_SHARE + ["EmployerSize", "IsPublicSector"] + SIC_COLS + ["SubmittedLate"]
FULL_FEATURES = BASE_FEATURES + ENGINEERED


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def code_to_section(code: str) -> str:
    code = code.strip()
    if code == "1":  # public sector marker, not an economic activity
        return "PUBMARK"
    code = code.zfill(5)  # restore a lost leading zero (1470 -> 01470)
    division = int(code[:2])
    for letter, lo, hi in SECTION_RANGES:
        if lo <= division <= hi:
            return letter
    return "UNKNOWN"


def sic_sections(cell) -> set[str]:
    if pd.isna(cell):
        return set()
    return {code_to_section(c) for c in str(cell).split(",") if c.strip()}


def exclusion_mask(df: pd.DataFrame) -> pd.Series:
    """Rows where the target is undefined or physically impossible (fixed rule, no sample statistics)."""
    fsum = df[FQ].sum(axis=1)
    single_sex = (fsum == 0) | (fsum == 400)
    gaps = df[[TARGET, ALT_TARGET]]
    impossible = (gaps >= 100).any(axis=1) | (gaps < -100).any(axis=1)
    return single_sex | impossible


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["IsPublicSector"] = out["DueDate"].astype(str).str.startswith("2026/03/31").astype(int)
    out["SubmittedLate"] = out["SubmittedAfterTheDeadline"].astype(str).str.lower().eq("true").astype(int)
    out["EmployerSize"] = pd.Categorical(out["EmployerSize"], categories=SIZE_ORDER, ordered=True)

    sections = out["SicCodes"].apply(sic_sections)
    for letter, _, _ in SECTION_RANGES:
        out[f"SIC_{letter}"] = sections.apply(lambda s, l=letter: int(l in s))
    out["SIC_PublicMarker"] = sections.apply(lambda s: int("PUBMARK" in s)).astype(int)
    out["SIC_Missing"] = out["SicCodes"].isna().astype(int)

    q = out[FQ].to_numpy(dtype=float)
    out["FemaleShare"] = q.mean(axis=1)                              # share of women in the workforce
    out["QuartileSlope"] = q[:, 3] - q[:, 0]                         # top minus lower quartile
    out["QuartileCurvature"] = (q[:, 1] + q[:, 2]) - (q[:, 0] + q[:, 3])
    out["FemaleShareAbove"] = (q[:, 2] + q[:, 3]) / np.maximum(q.sum(axis=1), 1e-9)  # women above the median
    out["BonusGap"] = out["MaleBonusPercent"] - out["FemaleBonusPercent"]
    out["MinorityShare"] = np.minimum(out["FemaleShare"], 100 - out["FemaleShare"])
    return out


def build_dataset(path: Path = RAW_PATH) -> pd.DataFrame:
    """Raw CSV -> cleaned modelling table with features and duplicate-report groups."""
    raw = load_raw(path)
    data = raw.loc[~exclusion_mask(raw)].reset_index(drop=True)
    data = add_features(data)
    data["dup_group"] = data.groupby(FIGURE_COLS, dropna=False, sort=False).ngroup()
    return data
