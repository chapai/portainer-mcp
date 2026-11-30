"""Unit tests for `src/portainer_mcp/env_roundtrip.py`.

The middleware only needs `client.get`, so the client is stubbed rather than
spun up: these tests assert on the payload that would be forwarded, which is
exactly the thing that used to be unsafe.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastmcp.exceptions import ToolError

from portainer_mcp.env_roundtrip import StackEnvRoundTripMiddleware
from portainer_mcp.redaction import SENTINEL

CURRENT = [
    {"name": "MCP_PROXY_AUTH_TOKEN", "value": "real-token"},
    {"name": "OTHER", "value": "real-other"},
]


class FakeClient:
    def __init__(self, env=CURRENT, status=200, body=None, exc=None):
        self.env = env
        self.status = status
        self.body = body
        self.exc = exc
        self.calls: list[str] = []

    async def get(self, path):
        self.calls.append(path)
        if self.exc is not None:
            raise self.exc
        if self.body is not None:
            return SimpleNamespace(status_code=self.status, json=lambda: self.body)
        return SimpleNamespace(
            status_code=self.status, json=lambda: {"Id": 10, "Env": self.env}
        )


def _ctx(tool: str, **arguments):
    return SimpleNamespace(
        message=SimpleNamespace(name=tool, arguments=dict(arguments))
    )


async def _run(middleware, context, seen: list | None = None):
    async def call_next(ctx):
        if seen is not None:
            seen.append(ctx.message.arguments)
        return "forwarded"

    return await middleware.on_call_tool(context=context, call_next=call_next)


# --- not a stack env tool ---------------------------------------------------


async def test_other_tools_pass_through_untouched():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("EndpointList")
    assert await _run(mw, ctx) == "forwarded"
    assert client.calls == []
    assert ctx.message.arguments == {}


# --- omitted Env ------------------------------------------------------------


async def test_omitted_env_is_preserved_not_cleared():
    # The trap: upstream does `stack.Env = payload.Env`, so a nil list wipes
    # every variable. The middleware sends the current list instead.
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackUpdate", id=10, StackFileContent="services: {}")
    await _run(mw, ctx)
    assert client.calls == ["/stacks/10"]
    assert ctx.message.arguments["Env"] == CURRENT


async def test_null_env_is_treated_as_omitted():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackUpdate", id=10, Env=None)
    await _run(mw, ctx)
    assert ctx.message.arguments["Env"] == CURRENT


async def test_omitted_env_preserved_for_stack_update_git():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackUpdateGit", id=10, RepositoryReferenceName="refs/heads/main")
    await _run(mw, ctx)
    assert ctx.message.arguments["Env"] == CURRENT


async def test_omitted_env_left_alone_for_redeploy():
    # StackGitRedeploy guards with `if payload.Env != nil`, so omitting it is
    # already safe and costs no upstream read.
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackGitRedeploy", id=10, Prune=False)
    await _run(mw, ctx)
    assert client.calls == []
    assert "Env" not in ctx.message.arguments


async def test_omitted_env_without_id_fails_closed():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    with pytest.raises(ToolError, match="`id` is required"):
        await _run(mw, _ctx("StackUpdate", StackFileContent="services: {}"))


# --- explicit clear / real values ------------------------------------------


async def test_explicit_empty_list_clears_without_a_read():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackUpdate", id=10, Env=[])
    await _run(mw, ctx)
    assert client.calls == []
    assert ctx.message.arguments["Env"] == []


async def test_real_values_pass_through_without_a_read():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    env = [{"name": "A", "value": "new"}]
    ctx = _ctx("StackUpdate", id=10, Env=env)
    await _run(mw, ctx)
    assert client.calls == []
    assert ctx.message.arguments["Env"] == env


# --- sentinel resolution ----------------------------------------------------


async def test_sentinel_is_replaced_with_the_stored_value():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    env = [
        {"name": "MCP_PROXY_AUTH_TOKEN", "value": SENTINEL},
        {"name": "NEW", "value": "brand-new"},
    ]
    ctx = _ctx("StackUpdate", id=10, Env=env)
    await _run(mw, ctx)
    assert client.calls == ["/stacks/10"]
    assert ctx.message.arguments["Env"] == [
        {"name": "MCP_PROXY_AUTH_TOKEN", "value": "real-token"},
        {"name": "NEW", "value": "brand-new"},
    ]


async def test_sentinel_resolved_for_redeploy():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackGitRedeploy", id=10, Env=[{"name": "OTHER", "value": SENTINEL}])
    await _run(mw, ctx)
    assert ctx.message.arguments["Env"] == [{"name": "OTHER", "value": "real-other"}]


async def test_unknown_sentinel_fails_closed():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackUpdate", id=10, Env=[{"name": "GHOST", "value": SENTINEL}])
    with pytest.raises(ToolError, match="GHOST"):
        await _run(mw, ctx)


async def test_unknown_sentinel_never_forwards_the_write():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    forwarded: list = []
    ctx = _ctx("StackUpdate", id=10, Env=[{"name": "GHOST", "value": SENTINEL}])
    with pytest.raises(ToolError):
        await _run(mw, ctx, seen=forwarded)
    assert forwarded == []


async def test_error_does_not_leak_stored_values():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackUpdate", id=10, Env=[{"name": "GHOST", "value": SENTINEL}])
    with pytest.raises(ToolError) as excinfo:
        await _run(mw, ctx)
    assert "real-token" not in str(excinfo.value)


async def test_docker_native_string_shape_is_resolved():
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackUpdate", id=10, Env=["MCP_PROXY_AUTH_TOKEN=[REDACTED]"])
    await _run(mw, ctx)
    assert ctx.message.arguments["Env"] == ["MCP_PROXY_AUTH_TOKEN=real-token"]


async def test_json_string_env_is_parsed_and_resolved():
    # Middleware sees raw arguments: a client that stringified the array must
    # still get the fix, and the array must be what reaches the tool.
    client = FakeClient()
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx(
        "StackUpdate",
        id="10",
        Env=json.dumps([{"name": "OTHER", "value": SENTINEL}]),
    )
    await _run(mw, ctx)
    assert ctx.message.arguments["Env"] == [{"name": "OTHER", "value": "real-other"}]


# --- upstream read failures -------------------------------------------------


async def test_http_error_on_read_fails_closed():
    client = FakeClient(status=403)
    mw = StackEnvRoundTripMiddleware(client)
    forwarded: list = []
    with pytest.raises(ToolError, match="HTTP 403"):
        await _run(mw, _ctx("StackUpdate", id=10), seen=forwarded)
    assert forwarded == []


async def test_transport_error_on_read_fails_closed():
    client = FakeClient(exc=httpx.ConnectError("boom"))
    mw = StackEnvRoundTripMiddleware(client)
    with pytest.raises(ToolError, match="ConnectError"):
        await _run(mw, _ctx("StackUpdate", id=10))


async def test_stack_without_env_yields_an_empty_list():
    client = FakeClient(env=None)
    mw = StackEnvRoundTripMiddleware(client)
    ctx = _ctx("StackUpdate", id=10)
    await _run(mw, ctx)
    assert ctx.message.arguments["Env"] == []
