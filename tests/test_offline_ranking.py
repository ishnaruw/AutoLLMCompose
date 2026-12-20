"""Exercise offline protections and the smoke contract without a provider."""

import socket
from unittest.mock import Mock

import pytest

from smoke import ranking_llm


def test_offline_guard_covers_dns_and_direct_connections():
    with socket.socket() as sock:
        for call, args in (
            (socket.getaddrinfo, ("localhost", 443)),
            (socket.create_connection, (("127.0.0.1", 0),)),
            (sock.connect, (("127.0.0.1", 0),)),
            (sock.connect_ex, (("127.0.0.1", 0),)),
        ):
            with pytest.raises(AssertionError, match="Network access blocked"):
                call(*args)


def test_smoke_requires_explicit_opt_in(monkeypatch):
    monkeypatch.setattr("sys.argv", ["ranking_llm", "--model", "synthetic"])
    backend = Mock()
    monkeypatch.setattr("src.llm.backends.FireworksBackend", backend)
    with pytest.raises(SystemExit) as error:
        ranking_llm.main()
    assert error.value.code == 2
    backend.assert_not_called()


def test_smoke_budget_and_no_retry_on_wrong_order():
    backend = Mock()
    backend.chat_json.return_value = '{"ranked":[{"candidate_id":"C01"},{"candidate_id":"C02"}]}'
    with pytest.raises(AssertionError, match="unexpected ranking"):
        ranking_llm.check_ranking(backend)
    backend.chat_json.assert_called_once()
    assert backend.chat_json.call_args.kwargs["max_tokens"] == 128
    assert backend.chat_json.call_args.kwargs["timeout_seconds"] == 20


def test_smoke_accepts_mocked_provider_ranking():
    backend = Mock()
    backend.chat_json.return_value = '{"ranked":[{"candidate_id":"C02"},{"candidate_id":"C01"}]}'
    ranking_llm.check_ranking(backend)
    backend.chat_json.assert_called_once()
