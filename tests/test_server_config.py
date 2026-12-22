"""Tests for safe Flask server defaults (FD-03)."""

import app as app_mod


def test_server_config_defaults_safe(monkeypatch):
    monkeypatch.delenv("FLASK_DEBUG", raising=False)
    monkeypatch.delenv("FLASK_HOST", raising=False)
    monkeypatch.delenv("FLASK_PORT", raising=False)
    cfg = app_mod.get_server_config()
    assert cfg["debug"] is False
    assert cfg["host"] == "127.0.0.1"
    assert cfg["port"] == 5000


def test_server_config_env_overrides(monkeypatch):
    monkeypatch.setenv("FLASK_DEBUG", "true")
    monkeypatch.setenv("FLASK_HOST", "127.0.0.1")
    monkeypatch.setenv("FLASK_PORT", "8080")
    cfg = app_mod.get_server_config()
    assert cfg["debug"] is True
    assert cfg["host"] == "127.0.0.1"
    assert cfg["port"] == 8080
    monkeypatch.setenv("FLASK_DEBUG", "0")
    assert app_mod.get_server_config()["debug"] is False
