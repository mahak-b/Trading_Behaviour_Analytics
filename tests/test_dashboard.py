from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(scope="module")
def dashboard():
    return AppTest.from_file(APP, default_timeout=30).run()


def test_overview_and_account_switch(dashboard):
    app = dashboard
    assert not app.exception
    first = app.metric[1].value
    app.sidebar.selectbox[0].select("AC-102").run()
    assert app.metric[1].value != first
    app.sidebar.selectbox[0].select("AC-101").run()


@pytest.mark.parametrize("section", ["Historical Analytics", "Behavioral Intelligence",
                                     "Anomaly Detection", "Reports", "Methodology"])
def test_navigation(dashboard, section):
    app = dashboard.sidebar.radio[1].set_value(section).run()
    assert not app.exception
    if section == "Historical Analytics":
        selector = next(s for s in app.selectbox if s.label == "Analysis")
        for choice in selector.options:
            selector.select(choice).run()
            assert not app.exception and len(app.get("plotly_chart")) >= 1
    if section == "Behavioral Intelligence":
        app.checkbox[0].check().run()
        assert not app.exception
    if section == "Anomaly Detection":
        assert len(app.dataframe) >= 1
    if section == "Reports":
        assert len(app.get("download_button")) == 3


def test_upload_landing_page(dashboard):
    app = dashboard.sidebar.radio[0].set_value("Upload CSV").run()
    assert not app.exception and len(app.get("file_uploader")) == 1
    assert any(h.value == "Upload a historical ledger" for h in app.header)
