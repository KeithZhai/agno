import json
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from agno.tools.tinyfish import AGENT_URL, BROWSER_URL, FETCH_URL, SEARCH_URL, TinyFishTools


def make_response(status: int, body: dict) -> httpx.Response:
    return httpx.Response(status, json=body, request=httpx.Request("GET", "https://test.invalid"))


@pytest.fixture
def tools():
    return TinyFishTools(api_key="test-key", all=True)


class FakeAsyncClient:
    """Stands in for httpx.AsyncClient and records the requests it receives."""

    calls: list = []
    response: httpx.Response

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, url, **kwargs):
        FakeAsyncClient.calls.append(("GET", url, kwargs))
        return FakeAsyncClient.response

    async def post(self, url, **kwargs):
        FakeAsyncClient.calls.append(("POST", url, kwargs))
        return FakeAsyncClient.response


@pytest.fixture
def fake_async_client(monkeypatch):
    FakeAsyncClient.calls = []
    monkeypatch.setattr("agno.tools.tinyfish.httpx.AsyncClient", FakeAsyncClient)
    return FakeAsyncClient


def test_default_and_optional_tools():
    names = set(TinyFishTools(api_key="k").functions)
    assert names == {"search_web", "fetch_pages", "run_web_agent"}

    browser_only = TinyFishTools(
        api_key="k", enable_search=False, enable_fetch=False, enable_agent=False, enable_browser=True
    )
    assert set(browser_only.functions) == {
        "browser_navigate_to",
        "browser_get_page_content",
        "browser_close_session",
    }


def test_reads_key_from_environment(monkeypatch):
    monkeypatch.setenv("TINYFISH_API_KEY", "env-key")
    assert TinyFishTools()._headers()["X-API-Key"] == "env-key"


def test_search_sends_documented_parameters(tools):
    body = {"query": "agents", "results": [{"position": 1, "title": "A", "url": "https://a.dev", "snippet": "s"}]}
    with patch("agno.tools.tinyfish.httpx.get", return_value=make_response(200, body)) as get:
        out = json.loads(
            tools.search_web(
                "agents",
                domain_type="news",
                include_domains=["github.com", "arxiv.org"],
                exclude_domains=["pinterest.com"],
                recency_minutes=60,
            )
        )

    assert out == {"query": "agents", "results": body["results"]}
    assert get.call_args.args[0] == SEARCH_URL
    assert get.call_args.kwargs["params"] == {
        "query": "agents",
        "page": 0,
        "domain_type": "news",
        "recency_minutes": 60,
        "include_domains": "github.com,arxiv.org",
        "exclude_domains": "pinterest.com",
    }
    assert get.call_args.kwargs["headers"]["X-API-Key"] == "test-key"


def test_search_rejects_recency_with_dates(tools):
    with patch("agno.tools.tinyfish.httpx.get") as get:
        out = json.loads(tools.search_web("q", recency_minutes=60, after_date="2026-01-01"))
    assert "error" in out
    get.assert_not_called()


def test_search_reports_api_errors(tools):
    with patch(
        "agno.tools.tinyfish.httpx.get", return_value=make_response(401, {"error": {"code": "INVALID_API_KEY"}})
    ):
        out = json.loads(tools.search_web("q"))
    assert "401" in out["error"]


@pytest.mark.asyncio
async def test_async_search_matches_sync(tools, fake_async_client):
    fake_async_client.response = make_response(200, {"query": "q", "results": []})
    out = json.loads(await tools.asearch_web("q", location="DE"))
    assert out == {"query": "q", "results": []}
    method, url, kwargs = fake_async_client.calls[0]
    assert (method, url) == ("GET", SEARCH_URL)
    assert kwargs["params"] == {"query": "q", "page": 0, "location": "DE"}


def test_fetch_truncates_and_keeps_errors():
    tools = TinyFishTools(api_key="test-key", max_content_length=10)
    body = {
        "results": [{"url": "https://a.dev", "final_url": "https://a.dev/", "title": "A", "text": "x" * 50}],
        "errors": [{"url": "https://b.invalid", "error": "invalid_url"}],
    }
    with patch("agno.tools.tinyfish.httpx.post", return_value=make_response(200, body)) as post:
        out = json.loads(tools.fetch_pages(["https://a.dev", "https://b.invalid"]))

    assert post.call_args.args[0] == FETCH_URL
    assert post.call_args.kwargs["json"] == {"urls": ["https://a.dev", "https://b.invalid"], "format": "markdown"}
    page = out["results"][0]
    assert page["text"].startswith("x" * 10) and "Truncated from 50" in page["text"]
    assert out["errors"] == body["errors"]


def test_fetch_rejects_more_than_ten_urls(tools):
    with patch("agno.tools.tinyfish.httpx.post") as post:
        out = json.loads(tools.fetch_pages([f"https://a.dev/{i}" for i in range(11)]))
    assert "error" in out
    post.assert_not_called()


@pytest.mark.asyncio
async def test_async_fetch(tools, fake_async_client):
    fake_async_client.response = make_response(200, {"results": [{"url": "https://a.dev", "text": "hi"}]})
    out = json.loads(await tools.afetch_pages(["https://a.dev"], links=True))
    assert out["results"][0]["links"] == []
    assert fake_async_client.calls[0][2]["json"] == {"urls": ["https://a.dev"], "format": "markdown", "links": True}


def test_agent_request_body():
    tools = TinyFishTools(api_key="test-key", browser_profile="stealth", proxy_country_code="de", profile_id="prof_1")
    body = {"run_id": "run_1", "status": "COMPLETED", "result": {"price": 799}, "error": None, "num_of_steps": 4}
    with patch("agno.tools.tinyfish.httpx.post", return_value=make_response(200, body)) as post:
        out = json.loads(tools.run_web_agent("https://shop.example", "Get the price"))

    assert out == body
    assert post.call_args.args[0] == AGENT_URL
    assert post.call_args.kwargs["json"] == {
        "url": "https://shop.example",
        "goal": "Get the price",
        "api_integration": "agno",
        "browser_profile": "stealth",
        "proxy_config": {"enabled": True, "country_code": "DE"},
        "use_profile": True,
        "profile_id": "prof_1",
    }


@pytest.mark.asyncio
async def test_async_agent_passes_failed_runs_through(tools, fake_async_client):
    body = {"run_id": "r", "status": "FAILED", "result": None, "error": {"message": "blocked"}, "num_of_steps": 2}
    fake_async_client.response = make_response(200, body)
    out = json.loads(await tools.arun_web_agent("https://x.example", "g", output_schema={"type": "object"}))
    assert out["status"] == "FAILED"
    assert fake_async_client.calls[0][2]["json"]["output_schema"] == {"type": "object"}


def test_agent_timeout_is_reported():
    tools = TinyFishTools(api_key="k", agent_timeout=5)
    with patch("agno.tools.tinyfish.httpx.post", side_effect=httpx.ReadTimeout("slow")):
        out = json.loads(tools.run_web_agent("https://x.example", "g"))
    assert "5 seconds" in out["error"]


def test_browser_content_needs_an_open_page(tools):
    assert "browser_navigate_to" in json.loads(tools.browser_get_page_content())["error"]


def test_browser_requires_playwright(tools, monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    with pytest.raises(ImportError, match="playwright"):
        tools.browser_navigate_to("https://example.com")


def fake_playwright(page):
    browser = MagicMock()
    browser.contexts = [MagicMock(pages=[page])]
    playwright = MagicMock()
    playwright.chromium.connect_over_cdp.return_value = browser
    starter = MagicMock()
    starter.start.return_value = playwright
    return starter, playwright, browser


def test_browser_session_lifecycle(tools, monkeypatch):
    pytest.importorskip("playwright.sync_api")
    page = MagicMock(url="https://example.com/")
    page.title.return_value = "Example Domain"
    page.inner_text.return_value = "Example Domain body"
    starter, playwright, browser = fake_playwright(page)
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: starter)
    session = {"session_id": "tf-1", "cdp_url": "wss://host.example/tf-1", "base_url": "https://host.example/tf-1"}

    with (
        patch("agno.tools.tinyfish.httpx.post", return_value=make_response(201, session)) as post,
        patch("agno.tools.tinyfish.httpx.delete") as delete,
    ):
        nav = json.loads(tools.browser_navigate_to("https://example.com"))
        tools.browser_navigate_to("https://example.com/2")
        content = tools.browser_get_page_content()
        closed = json.loads(tools.browser_close_session())

    assert nav == {"status": "complete", "title": "Example Domain", "url": "https://example.com/"}
    assert post.call_count == 1
    assert post.call_args.args[0] == BROWSER_URL
    playwright.chromium.connect_over_cdp.assert_called_once_with("wss://host.example/tf-1")
    assert content == "Example Domain body"
    assert closed == {"status": "closed"}
    browser.close.assert_called_once()
    assert delete.call_args.args[0] == f"{BROWSER_URL}/tf-1"
    assert tools._page is None and tools._session_id is None


def test_browser_failure_ends_session(tools, monkeypatch):
    pytest.importorskip("playwright.sync_api")
    page = MagicMock()
    page.goto.side_effect = RuntimeError("net::ERR_NAME_NOT_RESOLVED")
    starter, _, _ = fake_playwright(page)
    monkeypatch.setattr("playwright.sync_api.sync_playwright", lambda: starter)
    session = {"session_id": "tf-2", "cdp_url": "wss://host.example/tf-2"}

    with (
        patch("agno.tools.tinyfish.httpx.post", return_value=make_response(201, session)),
        patch("agno.tools.tinyfish.httpx.delete") as delete,
    ):
        out = json.loads(tools.browser_navigate_to("https://nope.invalid"))

    assert "ERR_NAME_NOT_RESOLVED" in out["error"]
    assert delete.call_args.args[0] == f"{BROWSER_URL}/tf-2"


@pytest.mark.asyncio
async def test_async_browser_session_lifecycle(tools, monkeypatch, fake_async_client):
    pytest.importorskip("playwright.async_api")
    page = MagicMock(url="https://example.com/")
    page.goto = AsyncMock()
    page.title = AsyncMock(return_value="Example Domain")
    page.inner_text = AsyncMock(return_value="body")
    browser = MagicMock(contexts=[MagicMock(pages=[page])])
    browser.close = AsyncMock()
    playwright = MagicMock()
    playwright.chromium.connect_over_cdp = AsyncMock(return_value=browser)
    playwright.stop = AsyncMock()
    starter = MagicMock()
    starter.start = AsyncMock(return_value=playwright)
    monkeypatch.setattr("playwright.async_api.async_playwright", lambda: starter)
    fake_async_client.response = make_response(201, {"session_id": "tf-3", "cdp_url": "wss://host.example/tf-3"})

    with patch("agno.tools.tinyfish.httpx.delete") as delete:
        nav = json.loads(await tools.abrowser_navigate_to("https://example.com"))
        content = await tools.abrowser_get_page_content()
        await tools.abrowser_close_session()

    assert nav["title"] == "Example Domain"
    assert content == "body"
    browser.close.assert_awaited_once()
    assert delete.call_args.args[0] == f"{BROWSER_URL}/tf-3"


def test_deepcopy_shares_live_browser(tools):
    from copy import deepcopy

    tools._page = object()
    copied = deepcopy(tools)
    assert copied is not tools
    assert copied._page is tools._page
    assert copied.functions.keys() == tools.functions.keys()
