import pytest

from src import config
from src.data import DataValidationError, clean, find_problems, validate


def test_clean_fixes_blank_total_charges(trained_env):
    raw = trained_env["raw"]
    assert (raw["TotalCharges"].str.strip() == "").any(), "sample data should contain blank TotalCharges"

    df = clean(raw)
    assert df["TotalCharges"].notna().all()
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()


def test_clean_data_passes_validation(trained_env):
    validate(clean(trained_env["raw"]))


def test_validation_catches_negative_tenure(trained_env):
    df = clean(trained_env["raw"])
    df.loc[0, "tenure"] = -3
    assert any("tenure" in p for p in find_problems(df))
    with pytest.raises(DataValidationError):
        validate(df)


def test_validation_catches_unknown_category(trained_env):
    df = clean(trained_env["raw"])
    df.loc[0, "Contract"] = "Weekly"
    assert any("Contract" in p for p in find_problems(df))


def test_validation_catches_missing_column(trained_env):
    df = clean(trained_env["raw"]).drop(columns=["tenure"])
    assert find_problems(df) == ["Missing columns: ['tenure']"]


def test_validation_catches_missing_values(trained_env):
    df = clean(trained_env["raw"])
    df.loc[0, "MonthlyCharges"] = None
    assert any("MonthlyCharges" in p for p in find_problems(df))


def test_target_not_required_for_inference_data(trained_env):
    df = clean(trained_env["raw"]).drop(columns=[config.TARGET])
    assert find_problems(df, require_target=False) == []
