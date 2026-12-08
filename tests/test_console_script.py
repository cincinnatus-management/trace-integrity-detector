"""The ``trace-integrity-test`` console script must run, not silently no-op (no inference server needed)."""

from __future__ import annotations

import inspect
import sys

from trace_integrity_detector.tests import test_runner


def test_console_script_entry_point_is_sync_and_callable() -> None:
    entry = inspect.getattr_static(test_runner, "main")
    assert callable(entry)
    assert not inspect.iscoroutinefunction(entry), "entry point must not be a bare coroutine function"


def test_run_tests_is_coroutine_so_wrapper_is_required() -> None:
    """Guards the reason the wrapper exists: calling run_tests() directly returns an un-awaited coroutine."""
    assert inspect.iscoroutinefunction(test_runner.run_tests)


def test_main_propagates_run_tests_exit_code(monkeypatch) -> None:
    seen: dict[str, object] = {}

    async def fake_run_tests(**kwargs):
        seen.update(kwargs)
        return 3  # non-zero on purpose: main() must propagate it

    async def fake_reachable(base_url: str, timeout: float) -> bool:
        seen["_probe"] = (base_url, timeout)
        return True

    monkeypatch.setattr(test_runner, "run_tests", fake_run_tests)
    monkeypatch.setattr(test_runner, "_server_reachable", fake_reachable)
    monkeypatch.setattr(sys, "argv", ["trace-integrity-test", "--base-url", "http://x:1/v1", "--timeout", "2.5"])
    try:
        test_runner.main()
    except SystemExit as exc:
        assert exc.code == 3
    else:  # pragma: no cover
        raise AssertionError("main() must sys.exit with run_tests()'s exit code")
    assert seen["_probe"] == ("http://x:1/v1", 2.5)
    assert seen["base_url"] == "http://x:1/v1" and seen["timeout"] == 2.5


def test_main_exits_2_when_server_unreachable(monkeypatch, capsys) -> None:
    ran: list[int] = []

    async def fake_run_tests(**kwargs):
        ran.append(1)
        return 0

    async def fake_unreachable(base_url: str, timeout: float) -> bool:
        return False

    monkeypatch.setattr(test_runner, "run_tests", fake_run_tests)
    monkeypatch.setattr(test_runner, "_server_reachable", fake_unreachable)
    monkeypatch.setattr(sys, "argv", ["trace-integrity-test", "--base-url", "http://dead:9/v1", "--timeout", "60"])
    try:
        test_runner.main()
    except SystemExit as exc:
        assert exc.code == 2
    else:  # pragma: no cover
        raise AssertionError("unreachable server must exit 2 before running the suite")
    assert ran == [], "suite must not start when the server is unreachable"
    err = capsys.readouterr().err
    assert "not reachable" in err and "http://dead:9/v1" in err


def test_probe_caps_itself_at_5s(monkeypatch) -> None:
    """A 60s --timeout must not turn the pre-flight probe into a 60s wait."""
    seen: dict[str, float] = {}

    async def fake_reachable(base_url: str, timeout: float) -> bool:
        seen["t"] = timeout
        return True

    async def fake_run_tests(**kwargs):
        return 0

    monkeypatch.setattr(test_runner, "run_tests", fake_run_tests)
    monkeypatch.setattr(test_runner, "_server_reachable", fake_reachable)
    monkeypatch.setattr(sys, "argv", ["trace-integrity-test", "--timeout", "60"])
    try:
        test_runner.main()
    except SystemExit:
        pass
    assert seen["t"] == 5.0


def test_server_reachable_is_false_on_connection_error(monkeypatch) -> None:
    import asyncio

    import httpx

    class BoomClient:
        def __init__(self, timeout: float) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url: str):
            raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "AsyncClient", BoomClient)
    assert asyncio.run(test_runner._server_reachable("http://127.0.0.1:9/v1", 2.0)) is False
