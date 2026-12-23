import os
from dataclasses import dataclass

from .setup import allows_destination


def _env_opt(name: str) -> str:
    return os.environ.get(f"CLAUDE_PLUGIN_OPTION_{name}") or os.environ.get(name) or ""


@dataclass
class Config:
    api_key: str
    host_url: str
    max_chars: int


def load_config() -> Config:
    try:
        max_chars = int(_env_opt("TRACEROOT_PLUGIN_MAX_CHARS") or "20000")
    except ValueError:
        max_chars = 20000
    key = _env_opt("TRACEROOT_API_KEY")
    host = _env_opt("TRACEROOT_HOST_URL") or "https://app.traceroot.ai"
    return Config(
        api_key=key if key and allows_destination(key, host) else "",
        host_url=host,
        max_chars=max_chars,
    )
