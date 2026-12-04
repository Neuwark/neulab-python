"""Resolve the API key and base URL: explicit arguments, then environment, then a `neulab` CLI profile.

The CLI stores profiles in ``~/.config/neulab/config.json`` and the secret in the OS keychain
(service ``neulab-cli``, account = profile name) or in ``credentials.json`` (mode 0600). Reading the
same places lets ``Neulab()`` work with no arguments on a machine where ``neulab configure`` ran.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from .errors import ConfigurationError

KEYCHAIN_SERVICE = "neulab-cli"


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    profile: Optional[str]
    source: str  # "argument" | "environment" | "profile:<name>"


def config_dir() -> Path:
    if os.environ.get("NEULAB_CONFIG_DIR"):
        return Path(os.environ["NEULAB_CONFIG_DIR"])
    if os.environ.get("XDG_CONFIG_HOME"):
        return Path(os.environ["XDG_CONFIG_HOME"]) / "neulab"
    return Path.home() / ".config" / "neulab"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"{path} is not readable JSON: {exc}") from exc


def _keychain_get(profile: str) -> Optional[str]:
    try:
        if sys.platform == "darwin" and shutil.which("security"):
            cmd = ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", profile, "-w"]
        elif sys.platform.startswith("linux") and shutil.which("secret-tool"):
            cmd = ["secret-tool", "lookup", "service", KEYCHAIN_SERVICE, "account", profile]
        else:
            return None
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        if out.returncode != 0:
            return None
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def profile_secret(profile: str, entry: dict) -> Optional[str]:
    if entry.get("secret_in") == "keychain":
        return _keychain_get(profile)
    return _read_json(config_dir() / "credentials.json").get(profile)


def is_loopback(url: str) -> bool:
    return (urlparse(url).hostname or "") in ("localhost", "127.0.0.1", "::1")


def resolve(
    api_key: Optional[str], base_url: Optional[str], profile: Optional[str], allow_insecure_http: bool = False
) -> Settings:
    cfg: dict = {}
    name = profile or os.environ.get("NEULAB_PROFILE")
    need_profile = not (api_key or os.environ.get("NEULAB_API_KEY")) or not (
        base_url or os.environ.get("NEULAB_API_URL")
    )
    if need_profile or name:
        cfg = _read_json(config_dir() / "config.json")
        name = name or cfg.get("default_profile") or "default"
    entry = (cfg.get("profiles") or {}).get(name or "", {})

    key, source = api_key, "argument"
    if not key and os.environ.get("NEULAB_API_KEY"):
        key, source = os.environ["NEULAB_API_KEY"], "environment"
    if not key and entry:
        key, source = profile_secret(name, entry), f"profile:{name}"
    url = base_url or os.environ.get("NEULAB_API_URL") or entry.get("api_url")

    if not key:
        raise ConfigurationError(
            "No API key. Pass api_key=, set NEULAB_API_KEY, or run `neulab configure`. "
            "Create a key in the dashboard under Account & billing → Developer API."
        )
    if not url:
        raise ConfigurationError("No API URL. Pass base_url=, set NEULAB_API_URL, or run `neulab configure`.")
    url = url.rstrip("/")
    scheme = urlparse(url).scheme
    if scheme not in ("http", "https"):
        raise ConfigurationError(f"API URL must start with https:// (got {url!r})")
    if scheme == "http" and not is_loopback(url) and not allow_insecure_http:
        raise ConfigurationError(
            f"Refusing to send an API key over plain HTTP to {url}; use https:// "
            "(allow_insecure_http=True overrides this for trusted private networks)."
        )
    return Settings(api_key=key, base_url=url, profile=name if source.startswith("profile") else None, source=source)
