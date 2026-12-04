from __future__ import annotations

import time
from typing import Callable, Optional

from ._config import resolve
from ._transport import Transport
from .resources.account import Account, Agents, Keys, Projects
from .resources.datasets import Datasets
from .resources.models import Docs, Models, Workflows
from .resources.traces import Traces
from .resources.training import Continuous, Training


class Neulab:
    """Client for the NeuLab developer platform API, authenticated with an account API key.

    >>> from neulab import Neulab
    >>> client = Neulab()                     # NEULAB_API_KEY / NEULAB_API_URL, or a `neulab configure` profile
    >>> client = Neulab(api_key="nk_...", base_url="https://api.example.com")
    >>> for agent in client.agents.list(): print(agent["name"], agent["model"])

    The client has exactly the permissions of its key (scopes, project allow-list, expiry). Every
    call goes through the same authorization layer as the dashboard; nothing talks to a database.

    Resources: ``account``, ``keys``, ``projects``, ``agents`` (``agents.model`` for attach/rollback),
    ``traces``, ``datasets``, ``training`` (``training.projects``), ``continuous``, ``models``,
    ``docs``, ``workflows``.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        *,
        profile: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        allow_insecure_http: bool = False,
        _sleep: Callable[[float], None] = time.sleep,
    ):
        settings = resolve(api_key, base_url, profile, allow_insecure_http)
        self.base_url = settings.base_url
        self.credential_source = settings.source
        self._sleep = _sleep
        self._transport = Transport(
            settings.base_url, settings.api_key, timeout=timeout, max_retries=max_retries, sleep=_sleep
        )
        self.account = Account(self)
        self.keys = Keys(self)
        self.projects = Projects(self)
        self.agents = Agents(self)
        self.traces = Traces(self)
        self.datasets = Datasets(self)
        self.training = Training(self)
        self.continuous = Continuous(self)
        self.models = Models(self)
        self.docs = Docs(self)
        self.workflows = Workflows(self)

    def __repr__(self) -> str:  # never shows the key
        return f"Neulab(base_url={self.base_url!r}, credentials={self.credential_source!r})"

    def request(self, method: str, path: str, *, params=None, json=None, timeout: Optional[float] = None):
        """Call any platform API path (the key's scopes still apply). Returns parsed JSON."""
        return self._transport.request(method, path, params=params, json_body=json, timeout=timeout)
