import os
from dataclasses import dataclass
from urllib.parse import urlparse


def _env_opt(name: str) -> str:
    return os.environ.get(f"CLAUDE_PLUGIN_OPTION_{name}") or os.environ.get(name) or ""


@dataclass
class Config:
    api_key: str
    host_url: str
    max_chars: int


# Plain http to one of these hosts never leaves the machine, so it stays
# allowed for local development.
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def host_url_error(host_url: str) -> str | None:
    """Return a refusal reason for `host_url`, or None when it may be used.

    The API key and all trace content are sent to this host, so plain http
    to a non-loopback host would put them on the wire in cleartext. That is
    refused (an error, not a warning), matching the sibling traceroot
    plugins: the pi extension (PR #29) and the CLI (PR #390) refuse the
    same configuration. https on any host, and http to a loopback host
    (localhost, 127.0.0.1, ::1), stay allowed.
    """
    try:
        parsed = urlparse(host_url)
    except ValueError:
        return f"host_url {host_url!r} is not a valid URL"
    if parsed.scheme == "http" and (parsed.hostname or "") not in LOOPBACK_HOSTS:
        return (
            "host_url uses plain http with a non-loopback host; the API key "
            "and trace payloads would be sent in cleartext. Use an https "
            "URL, or a loopback http host (localhost, 127.0.0.1, ::1)"
        )
    return None


def load_config() -> Config:
    try:
        max_chars = int(_env_opt("TRACEROOT_PLUGIN_MAX_CHARS") or "20000")
    except ValueError:
        max_chars = 20000
    return Config(
        api_key=_env_opt("TRACEROOT_API_KEY"),
        host_url=_env_opt("TRACEROOT_HOST_URL") or "https://app.traceroot.ai",
        max_chars=max_chars,
    )
