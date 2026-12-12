import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpg.data import FQ, TARGET, add_features, build_dataset, code_to_section, exclusion_mask  # noqa: E402
from gpg.evaluation import group_split  # noqa: E402


def test_sic_sections():
    assert code_to_section("1470") == "A"      # lost leading zero is restored
    assert code_to_section("85310") == "P"
    assert code_to_section("1") == "PUBMARK"   # public sector marker, not an industry


def test_exclusion_rule():
    df = pd.DataFrame({TARGET: [5.0, 100.0, 3.0], "DiffMeanHourlyPercent": [4.0, 50.0, 2.0],
                       **{c: [50.0, 50.0, 0.0] for c in FQ}})
    assert exclusion_mask(df).tolist() == [False, True, True]


def test_engineered_features_use_only_quartiles():
    row = {c: v for c, v in zip(FQ, [80.0, 60.0, 40.0, 20.0])}
    df = pd.DataFrame([{**row, "MaleBonusPercent": 10.0, "FemaleBonusPercent": 5.0, "DueDate": "2026/04/05",
                        "SubmittedAfterTheDeadline": "False", "EmployerSize": "250 to 499", "SicCodes": "85310"}])
    out = add_features(df).iloc[0]
    assert out["FemaleShare"] == 50.0
    assert out["QuartileSlope"] == -60.0
    assert np.isclose(out["FemaleShareAbove"], 0.3)
    assert out["SIC_P"] == 1 and out["IsPublicSector"] == 0


def test_group_split_has_no_shared_groups():
    data = build_dataset()
    tr, te = group_split(data, 0)
    assert not set(data.iloc[tr]["dup_group"]) & set(data.iloc[te]["dup_group"])
    assert len(data) == 11184
