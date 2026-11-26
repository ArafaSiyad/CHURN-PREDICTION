"""Smoke-test the Streamlit app headlessly: every page must render without an exception."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
PAGES = ["Predict", "Dataset Statistics", "Model & Feature Importance", "Prediction History", "Monitoring"]


def _open(page):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page, fresh_db):
    at = _open(page)
    assert not at.exception, [e.value for e in at.exception]


def test_prediction_flow(fresh_db):
    at = _open("Predict")
    at.button[0].click().run()  # the form's submit button
    assert not at.exception, [e.value for e in at.exception]

    assert any(m.label == "Churn probability" for m in at.metric)
    assert at.session_state["last_result"]["label"] in ("Likely to Churn", "Not Likely to Churn")

    history = _open("Prediction History")
    assert not history.exception
    assert any(m.label == "Predictions shown" and m.value == "1" for m in history.metric)
