import json
import os
import stat

import pytest

import neulab
from neulab import Neulab


def test_bearer_key_user_agent_and_json(api, client):
    api.on("GET", r"/api/v1/platform/account", {"auth": "api_key", "user": {"email": "dev@example.com"}})
    assert client.account.info()["auth"] == "api_key"
    method, path, _q, _b, headers = api.calls[-1]
    assert headers["Authorization"] == "Bearer nk_0123456789ab_secret"
    assert headers["User-Agent"].startswith(f"neulab-python/{neulab.__version__} ")


@pytest.mark.parametrize(
    "status,code,cls",
    [
        (401, "API_KEY_REVOKED", neulab.AuthenticationError),
        (403, "API_KEY_SCOPE_MISSING", neulab.PermissionDeniedError),
        (404, None, neulab.NotFoundError),
        (409, "DEPLOYMENT_IN_USE", neulab.ConflictError),
        (422, None, neulab.UnprocessableEntityError),
        (400, None, neulab.BadRequestError),
    ],
)
def test_status_maps_to_typed_error(api, client, status, code, cls):
    api.on("GET", r"/api/v1/platform/account", (status, {"error_code": code, "detail": "nope"}))
    with pytest.raises(cls) as e:
        client.account.info()
    err = e.value
    assert isinstance(err, neulab.APIError) and isinstance(err, neulab.NeuLabError)
    assert err.status_code == status and err.error_code == code and err.detail == "nope"
    assert "GET /api/v1/platform/account" in str(err)
    if code == "API_KEY_SCOPE_MISSING":
        assert "create a key with this scope" in str(err)


def test_validation_detail_list_is_kept_as_json(api, client):
    detail = [{"loc": ["body", "mode"], "msg": "Input should be 'drain' or 'now'"}]
    api.on("POST", r"/api/v1/lab/jobs/j1/cancel", (422, {"detail": detail}))
    with pytest.raises(neulab.UnprocessableEntityError) as e:
        client.request("POST", "/api/v1/lab/jobs/j1/cancel", json={"mode": "x"})
    assert json.loads(e.value.detail) == detail and e.value.body == {"detail": detail}


def test_get_retries_transient_errors_then_succeeds(api, client):
    hits = {"n": 0}

    def flaky(**_):
        hits["n"] += 1
        return (503, {"detail": "busy"}) if hits["n"] < 3 else {"ok": True}

    api.on("GET", r"/api/v1/platform/account", flaky)
    assert client.account.info() == {"ok": True} and hits["n"] == 3


def test_post_is_not_replayed_after_a_server_error(api, client):
    api.on("POST", r"/api/v1/lab/projects", (502, {"detail": "upstream"}))
    with pytest.raises(neulab.InternalServerError):
        client.training.projects.create("x")
    assert len(api.calls_to("POST", r"/api/v1/lab/projects")) == 1


def test_rate_limited_post_is_retried_honouring_retry_after(api, monkeypatch, tmp_path):
    slept = []
    monkeypatch.setenv("NEULAB_CONFIG_DIR", str(tmp_path))
    c = Neulab(api_key="nk_k", base_url=api.url, _sleep=slept.append)
    hits = {"n": 0}

    def limited(**_):
        hits["n"] += 1
        return (429, {"detail": "slow down"}, {"Retry-After": "7"}) if hits["n"] == 1 else {"id": "p1"}

    api.on("POST", r"/api/v1/lab/projects", limited)
    assert c.training.projects.create("x") == {"id": "p1"}
    assert slept == [7.0]


def test_retries_give_up_with_the_last_error(api, client):
    api.on("GET", r"/api/v1/platform/account", (503, {"detail": "down"}))
    with pytest.raises(neulab.InternalServerError):
        client.account.info()
    assert len(api.calls_to("GET", r"/api/v1/platform/account")) == 4  # first try + 3 retries


def test_unreachable_api_raises_connection_error(monkeypatch, tmp_path):
    monkeypatch.setenv("NEULAB_CONFIG_DIR", str(tmp_path))
    c = Neulab(api_key="nk_k", base_url="http://127.0.0.1:9", max_retries=1, _sleep=lambda s: None)
    with pytest.raises(neulab.APIConnectionError) as e:
        c.account.info()
    assert e.value.status_code == 0


# ── configuration ──────────────────────────────────────────────────────────
@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for k in ("NEULAB_API_KEY", "NEULAB_API_URL", "NEULAB_PROFILE", "XDG_CONFIG_HOME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NEULAB_CONFIG_DIR", str(tmp_path))
    return tmp_path


def test_environment_credentials(clean_env, monkeypatch):
    monkeypatch.setenv("NEULAB_API_KEY", "nk_env")
    monkeypatch.setenv("NEULAB_API_URL", "https://api.example.com/")
    c = Neulab()
    assert c.base_url == "https://api.example.com" and c.credential_source == "environment"
    assert "nk_env" not in repr(c)


def test_cli_profile_with_file_secret(clean_env):
    (clean_env / "config.json").write_text(
        json.dumps(
            {
                "default_profile": "work",
                "profiles": {
                    "work": {"api_url": "https://api.example.com", "secret_in": "file"},
                    "other": {"api_url": "https://other.example.com", "secret_in": "file"},
                },
            }
        )
    )
    (clean_env / "credentials.json").write_text(json.dumps({"work": "nk_work", "other": "nk_other"}))
    os.chmod(clean_env / "credentials.json", stat.S_IRUSR | stat.S_IWUSR)
    c = Neulab()
    assert (c.base_url, c.credential_source, c._transport.api_key) == (
        "https://api.example.com",
        "profile:work",
        "nk_work",
    )
    c2 = Neulab(profile="other")
    assert c2.base_url == "https://other.example.com" and c2._transport.api_key == "nk_other"


def test_explicit_arguments_win(clean_env, monkeypatch):
    monkeypatch.setenv("NEULAB_API_KEY", "nk_env")
    monkeypatch.setenv("NEULAB_API_URL", "https://env.example.com")
    c = Neulab(api_key="nk_arg", base_url="https://arg.example.com")
    assert c._transport.api_key == "nk_arg" and c.base_url == "https://arg.example.com"


def test_missing_key_or_url(clean_env, monkeypatch):
    with pytest.raises(neulab.ConfigurationError, match="No API key"):
        Neulab(base_url="https://api.example.com")
    with pytest.raises(neulab.ConfigurationError, match="No API URL"):
        Neulab(api_key="nk_x")


def test_plain_http_refused_except_loopback(clean_env):
    with pytest.raises(neulab.ConfigurationError, match="plain HTTP"):
        Neulab(api_key="nk_x", base_url="http://api.example.com")
    assert Neulab(api_key="nk_x", base_url="http://localhost:8007").base_url == "http://localhost:8007"
    assert Neulab(api_key="nk_x", base_url="http://10.0.0.5", allow_insecure_http=True)
    with pytest.raises(neulab.ConfigurationError):
        Neulab(api_key="nk_x", base_url="ftp://api.example.com")


def test_legacy_session_client_still_works(api):
    api.on("POST", r"/api/v1/auth/login", lambda body, **_: {"access_token": "jwt-" + body["email"]})
    api.on(
        "GET",
        r"/api/v1/lab/projects",
        lambda headers, **_: [{"id": "w1", "name": "Default Training Lab", "auth": headers["Authorization"]}],
    )
    legacy = neulab.NeuLabClient(base_url=api.url)
    assert legacy.login("a@b.c", "pw") == "jwt-a@b.c"
    assert legacy.ensure_workspace()["auth"] == "Bearer jwt-a@b.c"
    api.on("GET", r"/api/v1/lab/specs", (403, {"detail": "no"}))
    with pytest.raises(neulab.NeuLabError) as e:
        legacy.list_specs()
    assert e.value.status_code == 403
