"""Keep pytest collection and execution offline, even with provider keys configured."""

import socket

import pytest


@pytest.fixture(autouse=True)
def isolate_default_logs(tmp_path, monkeypatch):
    """Keep unconfigured test diagnostics out of the experiment logs."""
    from src.core import run_logging

    monkeypatch.setattr(run_logging, "_WARNING_LOG_PATH", tmp_path / "warnings.log")
    monkeypatch.setattr(run_logging, "_ERROR_LOG_PATH", tmp_path / "errors.log")
    monkeypatch.setattr(run_logging, "_INVALID_CASES_LOG_PATH", tmp_path / "invalid_cases.log")


def _offline(*args, **kwargs):
    raise AssertionError("Network access blocked by offline pytest policy. Use a fixture or fake client.")


def pytest_configure(config):
    # Install before importing test modules. A per-test fixture starts too late.
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    patch.setenv("HF_HUB_OFFLINE", "1")
    patch.setenv("PYTHON_DOTENV_DISABLED", "1")
    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "create_connection"):
        patch.setattr(socket, name, _offline)
    for name in ("connect", "connect_ex", "sendto", "sendmsg"):
        if hasattr(socket.socket, name):
            patch.setattr(socket.socket, name, _offline)
