"""Tests for config.py: TRACEROOT_PLUGIN_MAX_CHARS parsing."""

import pytest

from traceroot_observability.config import load_config


@pytest.mark.parametrize("raw", ["0", "-5", "not-a-number"])
def test_load_config_falls_back_to_default_for_out_of_range_max_chars(monkeypatch, raw):
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_CHARS", raw)
    assert load_config().max_chars == 20000


def test_load_config_accepts_a_valid_positive_max_chars(monkeypatch):
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_CHARS", "500")
    assert load_config().max_chars == 500
