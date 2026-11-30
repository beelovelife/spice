from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

import spice.llm.config as config_module
import spice.tools.web as web_module
from spice.tools.base import ToolContext
from spice.tools.tool_registry import (
    ToolCallError,
    ToolRegistry,
    create_coding_tools,
    create_read_only_tools,
)


@pytest.fixture
def configure(monkeypatch, tmp_path):
    settings = tmp_path / "settings.json"
    secrets = tmp_path / "secrets.json"
    monkeypatch.setattr(config_module, "SETTINGS_PATH", settings)
    monkeypatch.setattr(config_module, "SECRETS_PATH", secrets)
    for name in (
        "TAVILY_API_KEY",
        "DEEPSEEK_SEARCH_API_KEY",
        "DEEPSEEK_API_KEY",
        "CUSTOM_WEB_KEY",
        "TAVILY_HTTP_PROXY",
        "TAVILY_HTTPS_PROXY",
    ):
        monkeypatch.delenv(name, raising=False)

    def configure_backend(provider="tavily", *, api_key_env=None, keys=None):
        web = {"provider": provider}
        if api_key_env is not None:
            web["providers"] = {provider: {"api_key_env": api_key_env}}
        settings.write_text(json.dumps({"web": web}), encoding="utf-8")
        secrets.write_text(
            json.dumps(
                keys
                if keys is not None
                else {
                    "TAVILY_API_KEY": "tavily-web-secret",
                    "DEEPSEEK_SEARCH_API_KEY": "deepseek-web-secret",
                    "DEEPSEEK_API_KEY": "model-secret",
                    "deepseek": "legacy-model-secret",
                }
            ),
            encoding="utf-8",
        )

    configure_backend()
    return configure_backend


@pytest.fixture
def service(monkeypatch):
    state = SimpleNamespace(payload={}, status=200, error=None, requests=[], clients=[])
    original_client = httpx.AsyncClient

    def handler(request):
        state.requests.append(request)
        if state.error:
            raise state.error
        return httpx.Response(state.status, json=state.payload)

    def client_factory(**kwargs):
        client = original_client(
            transport=httpx.MockTransport(handler), trust_env=False, **kwargs
        )
        state.clients.append(client)
        return client

    monkeypatch.setattr(web_module.httpx, "AsyncClient", client_factory)
    return state


def execute(name, arguments, tmp_path):
    tool = next(tool for tool in web_module.create_web_tools() if tool.name == name)
    return asyncio.run(tool.execute(arguments, ToolContext(cwd=tmp_path)))


@pytest.mark.parametrize("provider", ["deepseek", "tavily"])
def test_search_uses_selected_backend_and_separate_key(
    configure, service, tmp_path, provider
):
    configure(provider)
    service.payload = {
        "results": [
            {
                "title": "Spice",
                "url": "https://example.com/spice",
                "content": "Tavily summary",
                "summary": "DeepSeek summary",
                "snippet": "Short snippet",
            }
        ]
    }

    result = execute("web_search", {"query": " spice ", "max_results": 2}, tmp_path)

    assert not result.is_error
    assert result.details == {
        "provider": provider,
        "result_count": 1,
        "output_truncated": False,
    }
    assert "https://example.com/spice" in result.content
    request = service.requests[0]
    assert request.headers["authorization"] == f"Bearer {provider}-web-secret"
    payload = json.loads(request.content)
    assert payload["query"] == "spice"
    if provider == "deepseek":
        assert str(request.url) == "https://api.deepseek.com/v1/tools/search"
        assert payload["count"] == 2
        assert "DeepSeek summary" in result.content
        assert "Short snippet" not in result.content
    else:
        assert str(request.url) == "https://api.tavily.com/search"
        assert payload["max_results"] == 2
        assert "Tavily summary" in result.content
    assert all(client.is_closed for client in service.clients)


@pytest.mark.parametrize("provider", ["deepseek", "tavily"])
def test_fetch_reads_page_from_selected_backend(configure, service, tmp_path, provider):
    configure(provider)
    page = "# Spice\nPage contents"
    service.payload = (
        {"title": "Spice", "content": page}
        if provider == "deepseek"
        else {
            "results": [{"url": "https://example.com/spice", "raw_content": page}],
            "failed_results": [],
        }
    )

    result = execute("web_fetch", {"url": "https://example.com/spice"}, tmp_path)

    assert not result.is_error
    assert page in result.content
    assert "https://example.com/spice" in result.content
    assert result.details["provider"] == provider
    request = service.requests[0]
    assert request.headers["authorization"] == f"Bearer {provider}-web-secret"
    payload = json.loads(request.content)
    if provider == "deepseek":
        assert str(request.url) == "https://api.deepseek.com/v1/tools/fetch"
        assert payload == {"url": "https://example.com/spice"}
    else:
        assert str(request.url) == "https://api.tavily.com/extract"
        assert payload["urls"] == ["https://example.com/spice"]
        assert payload["format"] == "markdown"
    assert all(client.is_closed for client in service.clients)


@pytest.mark.parametrize(
    "provider,key_name",
    [
        ("deepseek", "DEEPSEEK_SEARCH_API_KEY"),
        ("tavily", "TAVILY_API_KEY"),
    ],
)
@pytest.mark.parametrize(
    "tool,args",
    [
        ("web_search", {"query": "spice"}),
        ("web_fetch", {"url": "https://example.com"}),
    ],
)
def test_missing_web_key_does_not_use_model_or_other_backend_key(
    configure,
    service,
    tmp_path,
    monkeypatch,
    provider,
    key_name,
    tool,
    args,
):
    keys = {"DEEPSEEK_API_KEY": "model-secret", "deepseek": "legacy-model-secret"}
    other_key = (
        "TAVILY_API_KEY" if provider == "deepseek" else "DEEPSEEK_SEARCH_API_KEY"
    )
    keys[other_key] = "other-backend-secret"
    configure(provider, keys=keys)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "model-env-secret")

    result = execute(tool, args, tmp_path)

    assert result.is_error
    assert result.disposition == "recoverable"
    assert result.error_code == "tool_configuration_missing"
    assert key_name in result.content
    assert not service.requests


@pytest.mark.parametrize("provider", ["deepseek", "tavily"])
def test_custom_web_key_environment_reference(
    configure, service, tmp_path, monkeypatch, provider
):
    configure(
        provider,
        api_key_env="CUSTOM_WEB_KEY",
        keys={"CUSTOM_WEB_KEY": "secret-file-key"},
    )
    monkeypatch.setenv("CUSTOM_WEB_KEY", "environment-web-key")
    service.payload = {"results": []}

    result = execute("web_search", {"query": "spice"}, tmp_path)

    assert not result.is_error
    assert service.requests[0].headers["authorization"] == "Bearer environment-web-key"
    assert result.details["result_count"] == 0


def test_unknown_provider_is_not_silently_replaced(configure, service, tmp_path):
    configure("unknown")
    result = execute("web_search", {"query": "spice"}, tmp_path)
    assert result.error_code == "tool_configuration_invalid"
    assert not service.requests


@pytest.mark.parametrize(
    "url",
    [
        "",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "https:///missing-host",
        "https://user:password@example.com",
        "https://example.com:99999",
        "https://[broken",
        "https://example.com/a b",
        "https://example.com/" + "a" * 8192,
    ],
)
def test_fetch_rejects_invalid_urls_before_request(configure, service, tmp_path, url):
    result = execute("web_fetch", {"url": url}, tmp_path)
    assert result.is_error
    assert not service.requests


def test_deepseek_query_limit_is_validated(configure, service, tmp_path):
    configure("deepseek")
    result = execute("web_search", {"query": "字" * 129}, tmp_path)
    assert result.is_error
    assert "128" in result.content
    assert not service.requests


def test_empty_query_is_rejected(configure, service, tmp_path):
    result = execute("web_search", {"query": "  "}, tmp_path)
    assert result.is_error
    assert not service.requests


@pytest.mark.parametrize("provider", ["deepseek", "tavily"])
@pytest.mark.parametrize(
    "tool,args",
    [
        ("web_search", {"query": "spice"}),
        ("web_fetch", {"url": "https://example.com"}),
    ],
)
@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_failures_are_recoverable_and_close_clients(
    configure,
    service,
    tmp_path,
    provider,
    tool,
    args,
    status,
):
    configure(provider)
    service.status = status
    service.payload = {"error": {"message": "service unavailable"}}
    result = execute(tool, args, tmp_path)
    assert result.is_error
    assert result.error_code == f"{tool}_failed"
    assert result.disposition == "recoverable"
    assert all(client.is_closed for client in service.clients)


@pytest.mark.parametrize("provider", ["deepseek", "tavily"])
def test_timeout_is_reported_and_client_closed(configure, service, tmp_path, provider):
    configure(provider)
    service.error = httpx.ReadTimeout("timed out")
    result = execute("web_search", {"query": "spice"}, tmp_path)
    assert result.error_code == "web_search_failed"
    assert "timeout" in result.content
    assert all(client.is_closed for client in service.clients)


@pytest.mark.parametrize("provider", ["deepseek", "tavily"])
def test_backend_errors_do_not_expose_key(configure, service, tmp_path, provider):
    configure(provider)
    service.error = RuntimeError(f"Rejected {provider}-web-secret")
    result = execute("web_search", {"query": "spice"}, tmp_path)
    assert result.is_error
    assert f"{provider}-web-secret" not in result.content
    assert "[redacted]" in result.content


@pytest.mark.parametrize(
    "payload", [None, {}, {"results": "wrong"}, {"results": [None]}]
)
def test_malformed_search_response_is_not_success(
    configure, service, tmp_path, payload
):
    configure("deepseek")
    service.payload = payload
    result = execute("web_search", {"query": "spice"}, tmp_path)
    assert result.error_code == "web_search_failed"


@pytest.mark.parametrize(
    "provider,payload",
    [
        ("deepseek", {"content": ""}),
        ("deepseek", {"content": []}),
        ("deepseek", None),
        ("tavily", {"results": [], "failed_results": [{"error": "unavailable"}]}),
        ("tavily", {"results": [{"raw_content": ""}]}),
        ("tavily", {"results": [None]}),
    ],
)
def test_missing_page_content_is_failure(
    configure, service, tmp_path, provider, payload
):
    configure(provider)
    service.payload = payload
    result = execute("web_fetch", {"url": "https://example.com"}, tmp_path)
    assert result.error_code == "web_fetch_failed"


@pytest.mark.parametrize("tool", ["web_search", "web_fetch"])
@pytest.mark.parametrize("provider", ["deepseek", "tavily"])
def test_long_output_preserves_full_content(
    configure, service, tmp_path, provider, tool
):
    configure(provider)
    text = "page content " * 3000
    if tool == "web_search":
        service.payload = {
            "results": [
                {
                    "title": "Spice",
                    "url": "https://example.com",
                    "summary": text,
                    "content": text,
                }
            ]
        }
        arguments = {"query": "spice"}
    else:
        service.payload = (
            {"content": text}
            if provider == "deepseek"
            else {"results": [{"raw_content": text}]}
        )
        arguments = {"url": "https://example.com"}

    result = execute(tool, arguments, tmp_path)

    assert not result.is_error
    assert result.details["output_truncated"]
    assert text.rstrip() in result.full_content
    assert len(result.content) < len(result.full_content)


def test_both_web_tools_are_registered_and_validate_arguments():
    for tools in (create_coding_tools(), create_read_only_tools()):
        registry = ToolRegistry(tools)
        assert registry.get("web_search") is not None
        assert registry.get("web_fetch") is not None
        assert registry.get("web_fetch").concurrency == "parallel"
        assert not registry.get("web_fetch").requires_confirmation
        assert isinstance(registry.prepare_call("web_fetch", {}), ToolCallError)
        assert isinstance(
            registry.prepare_call(
                "web_fetch", {"url": "https://example.com", "backend": "deepseek"}
            ),
            ToolCallError,
        )
        assert isinstance(
            registry.prepare_call("web_search", {"query": "spice", "max_results": 11}),
            ToolCallError,
        )
