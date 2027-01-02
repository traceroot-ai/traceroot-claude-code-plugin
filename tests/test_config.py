from traceroot_observability import emit
from traceroot_observability.config import host_url_error, load_config


def test_non_loopback_http_host_is_refused():
    for url in [
        "http://example.com",
        "http://collector.example.com:8000",
        "http://192.168.1.10:8000",
        "http://[2001:db8::1]:8000",
    ]:
        error = host_url_error(url)
        assert error is not None and "plain http" in error, url


def test_https_host_is_accepted_on_any_host():
    assert host_url_error("https://app.traceroot.ai") is None
    assert host_url_error("https://collector.example.com:8000") is None


def test_loopback_http_host_is_accepted():
    for url in ["http://localhost:8000", "http://127.0.0.1:8000", "http://[::1]:8000"]:
        assert host_url_error(url) is None, url


def test_handle_stop_refuses_non_loopback_http_before_tracer_init(monkeypatch):
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    monkeypatch.setenv("TRACEROOT_HOST_URL", "http://collector.example.com")
    assert load_config().host_url == "http://collector.example.com"

    def _boom(cfg, git):
        raise AssertionError("tracer must not be initialised for a refused host")

    monkeypatch.setattr(emit, "_tracer", _boom)
    # Must return quietly (fail-open hook) without touching the tracer.
    emit.handle_stop({"session_id": "s1", "transcript_path": "/nonexistent.jsonl"})
