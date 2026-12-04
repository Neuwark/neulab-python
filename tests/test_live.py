"""Read-only checks against a running platform: pytest -m live (needs NEULAB_API_KEY and NEULAB_API_URL).

The full write path (dataset → training → deployment → agent) is examples/lifecycle.py.
"""

import os

import pytest

import neulab

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def live():
    if not (os.environ.get("NEULAB_API_KEY") and os.environ.get("NEULAB_API_URL")):
        pytest.skip("NEULAB_API_KEY and NEULAB_API_URL are not set")
    return neulab.Neulab()


@pytest.fixture(scope="module")
def agent(live):
    agents = live.agents.list()
    if not agents:
        pytest.skip("the key reaches no agents")
    return agents[0]


def test_account_reports_api_key_auth(live):
    info = live.account.info()
    assert info["auth"] == "api_key" and info["api_key"]["key_id"]


def test_traces_and_spans(live, agent):
    runs = live.traces.list(agent["project_uid"], limit=3)
    assert len(runs) <= 3
    if runs:
        assert live.traces.get(agent["project_uid"], runs[0]["id"])["id"] == runs[0]["id"]
        assert isinstance(live.traces.spans(agent["project_uid"], runs[0]["id"]), list)


def test_catalog_reads(live, agent):
    assert isinstance(live.datasets.list(agent["project_uid"]), list)
    assert isinstance(live.models.deployments(), list)
    assert isinstance(live.agents.model.history(agent["project_uid"]), list)
    assert "neulab" in live.docs.markdown().lower()


def test_unknown_resource_is_not_found(live):
    with pytest.raises(neulab.NotFoundError):
        live.training.get("00000000-0000-0000-0000-000000000000")


def test_wrong_secret_is_rejected():
    bad = neulab.Neulab(api_key="nk_000000000000_" + "x" * 40, max_retries=0)
    with pytest.raises(neulab.AuthenticationError) as e:
        bad.account.info()
    assert e.value.error_code == "INVALID_API_KEY"
