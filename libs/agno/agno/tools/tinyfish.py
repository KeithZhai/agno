import json
from os import getenv
from typing import Any, Dict, List, Literal, Optional, Tuple

import httpx

from agno.tools import Toolkit
from agno.utils.log import log_debug, log_error

SEARCH_URL = "https://api.search.tinyfish.ai"
FETCH_URL = "https://api.fetch.tinyfish.ai"
AGENT_URL = "https://agent.tinyfish.ai/v1/automation/run"
BROWSER_URL = "https://api.browser.tinyfish.ai"


class TinyFishTools(Toolkit):
    """TinyFish tools for web search, reading pages, a web agent and a remote browser.

    - Search: web, news or research-paper results with recency, date, country, language and domain filters.
    - Fetch: read up to 10 URLs in one call (JavaScript pages included) as markdown, HTML or JSON.
    - Agent: give a goal and a URL; a web agent runs a real browser and returns a structured result.
    - Browser (off by default): a TinyFish remote browser session the agent drives step by step.

    Args:
        api_key (Optional[str]): TinyFish API key. Defaults to the TINYFISH_API_KEY environment variable.
        enable_search (bool): Enable `search_web`. Default is True.
        enable_fetch (bool): Enable `fetch_pages`. Default is True.
        enable_agent (bool): Enable `run_web_agent`. Default is True.
        enable_browser (bool): Enable the browser session tools (`browser_navigate_to`,
            `browser_get_page_content`, `browser_close_session`). Needs `playwright`. Default is False.
        all (bool): Enable all tools. Default is False.
        max_content_length (Optional[int]): Truncate each page's content to this many characters. Default is 20000.
        browser_profile (Optional[str]): "lite" or "stealth" for web agent runs on bot-protected sites.
        proxy_country_code (Optional[str]): Proxy exit country for web agent runs and browser sessions, e.g. "US".
        use_profile (bool): Run the web agent with your saved Browser Context Profile (signed-in sites).
        profile_id (Optional[str]): A specific Browser Context Profile for the web agent; implies use_profile.
        agent_timeout (int): Seconds to wait for a web agent run. Default is 900.
        timeout (int): Seconds to wait for search, fetch and browser API calls. Default is 60.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        enable_search: bool = True,
        enable_fetch: bool = True,
        enable_agent: bool = True,
        enable_browser: bool = False,
        all: bool = False,
        max_content_length: Optional[int] = 20000,
        browser_profile: Optional[Literal["lite", "stealth"]] = None,
        proxy_country_code: Optional[str] = None,
        use_profile: bool = False,
        profile_id: Optional[str] = None,
        agent_timeout: int = 900,
        timeout: int = 60,
        **kwargs,
    ):
        self.api_key: Optional[str] = api_key or getenv("TINYFISH_API_KEY")
        if not self.api_key:
            log_error("TINYFISH_API_KEY not set. Please set the TINYFISH_API_KEY environment variable.")

        self.max_content_length = max_content_length
        self.browser_profile = browser_profile
        self.proxy_country_code = proxy_country_code.upper() if proxy_country_code else None
        self.use_profile = use_profile or profile_id is not None
        self.profile_id = profile_id
        self.agent_timeout = agent_timeout
        self.timeout = timeout

        self._session_id: Optional[str] = None
        self._cdp_url: Optional[str] = None
        self._playwright: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._async_playwright: Any = None
        self._async_browser: Any = None
        self._async_page: Any = None

        tools: List[Any] = []
        async_tools: List[Tuple[Any, str]] = []
        if all or enable_search:
            tools.append(self.search_web)
            async_tools.append((self.asearch_web, "search_web"))
        if all or enable_fetch:
            tools.append(self.fetch_pages)
            async_tools.append((self.afetch_pages, "fetch_pages"))
        if all or enable_agent:
            tools.append(self.run_web_agent)
            async_tools.append((self.arun_web_agent, "run_web_agent"))
        if all or enable_browser:
            tools.extend([self.browser_navigate_to, self.browser_get_page_content, self.browser_close_session])
            async_tools.extend(
                [
                    (self.abrowser_navigate_to, "browser_navigate_to"),
                    (self.abrowser_get_page_content, "browser_get_page_content"),
                    (self.abrowser_close_session, "browser_close_session"),
                ]
            )

        super().__init__(name="tinyfish_tools", tools=tools, async_tools=async_tools, **kwargs)

    def __deepcopy__(self, memo: Dict[int, Any]) -> "TinyFishTools":
        """Copy toolkit state but share any live browser connection."""
        from copy import deepcopy

        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        for name in ("_playwright", "_browser", "_page", "_async_playwright", "_async_browser", "_async_page"):
            value = getattr(self, name)
            if value is not None:
                memo.setdefault(id(value), value)
        for name, value in self.__dict__.items():
            setattr(copied, name, deepcopy(value, memo))
        return copied

    def _headers(self) -> Dict[str, str]:
        return {"X-API-Key": self.api_key or "", "Content-Type": "application/json"}

    def _truncate(self, text: Any) -> Any:
        if isinstance(text, str) and self.max_content_length is not None and len(text) > self.max_content_length:
            return text[: self.max_content_length] + f"\n\n[Truncated from {len(text)} characters]"
        return text

    @staticmethod
    def _error(service: str, response: httpx.Response) -> str:
        return json.dumps({"error": f"TinyFish {service} error {response.status_code}: {response.text[:300]}"})

    # Search

    def _search_params(
        self,
        query: str,
        domain_type: str,
        location: Optional[str],
        language: Optional[str],
        include_domains: Optional[List[str]],
        exclude_domains: Optional[List[str]],
        recency_minutes: Optional[int],
        after_date: Optional[str],
        before_date: Optional[str],
        page: int,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"query": query, "page": page}
        if domain_type != "web":
            params["domain_type"] = domain_type
        optional = {
            "location": location,
            "language": language,
            "recency_minutes": recency_minutes,
            "after_date": after_date,
            "before_date": before_date,
        }
        params.update({key: value for key, value in optional.items() if value is not None})
        if include_domains:
            params["include_domains"] = ",".join(include_domains)
        if exclude_domains:
            params["exclude_domains"] = ",".join(exclude_domains)
        return params

    @staticmethod
    def _search_result(response: httpx.Response, query: str) -> str:
        if response.status_code >= 300:
            return TinyFishTools._error("Search", response)
        data = response.json()
        return json.dumps({"query": data.get("query", query), "results": data.get("results", [])})

    def search_web(
        self,
        query: str,
        domain_type: Literal["web", "news", "research_paper"] = "web",
        location: Optional[str] = None,
        language: Optional[str] = None,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        recency_minutes: Optional[int] = None,
        after_date: Optional[str] = None,
        before_date: Optional[str] = None,
        page: int = 0,
    ) -> str:
        """Search the web, news or research papers with TinyFish and get ranked results (title, url, snippet).
        Use it to find pages about a topic; use fetch_pages to read the pages you found.

        Args:
            query (str): The search query.
            domain_type (str): "web" (default), "news" for news articles, or "research_paper" for academic papers.
            location (Optional[str]): Country code for geo-targeted results, e.g. "US" or "DE".
            language (Optional[str]): Language code for results, e.g. "en" or "de".
            include_domains (Optional[List[str]]): Only return results from these domains.
            exclude_domains (Optional[List[str]]): Never return results from these domains.
            recency_minutes (Optional[int]): Only results from the past N minutes. Do not combine with dates.
            after_date (Optional[str]): Only results after this date (YYYY-MM-DD).
            before_date (Optional[str]): Only results before this date (YYYY-MM-DD).
            page (int): Result page, starting from 0.

        Returns:
            str: JSON with the query and a list of results.
        """
        if recency_minutes is not None and (after_date or before_date):
            return json.dumps({"error": "Use either recency_minutes or after_date/before_date, not both"})
        params = self._search_params(
            query, domain_type, location, language, include_domains, exclude_domains,
            recency_minutes, after_date, before_date, page,
        )  # fmt: skip
        try:
            response = httpx.get(SEARCH_URL, params=params, headers=self._headers(), timeout=self.timeout)
        except httpx.HTTPError as e:
            return json.dumps({"error": f"TinyFish Search request failed: {e}"})
        return self._search_result(response, query)

    async def asearch_web(
        self,
        query: str,
        domain_type: Literal["web", "news", "research_paper"] = "web",
        location: Optional[str] = None,
        language: Optional[str] = None,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        recency_minutes: Optional[int] = None,
        after_date: Optional[str] = None,
        before_date: Optional[str] = None,
        page: int = 0,
    ) -> str:
        """Search the web, news or research papers with TinyFish and get ranked results (title, url, snippet).
        Use it to find pages about a topic; use fetch_pages to read the pages you found.

        Args:
            query (str): The search query.
            domain_type (str): "web" (default), "news" for news articles, or "research_paper" for academic papers.
            location (Optional[str]): Country code for geo-targeted results, e.g. "US" or "DE".
            language (Optional[str]): Language code for results, e.g. "en" or "de".
            include_domains (Optional[List[str]]): Only return results from these domains.
            exclude_domains (Optional[List[str]]): Never return results from these domains.
            recency_minutes (Optional[int]): Only results from the past N minutes. Do not combine with dates.
            after_date (Optional[str]): Only results after this date (YYYY-MM-DD).
            before_date (Optional[str]): Only results before this date (YYYY-MM-DD).
            page (int): Result page, starting from 0.

        Returns:
            str: JSON with the query and a list of results.
        """
        if recency_minutes is not None and (after_date or before_date):
            return json.dumps({"error": "Use either recency_minutes or after_date/before_date, not both"})
        params = self._search_params(
            query, domain_type, location, language, include_domains, exclude_domains,
            recency_minutes, after_date, before_date, page,
        )  # fmt: skip
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.get(SEARCH_URL, params=params, headers=self._headers())
        except httpx.HTTPError as e:
            return json.dumps({"error": f"TinyFish Search request failed: {e}"})
        return self._search_result(response, query)

    # Fetch

    def _fetch_result(self, response: httpx.Response, links: bool) -> str:
        if response.status_code >= 300:
            return self._error("Fetch", response)
        data = response.json()
        pages = []
        for result in data.get("results", []):
            page = {
                "url": result.get("url"),
                "final_url": result.get("final_url"),
                "title": result.get("title"),
                "text": self._truncate(result.get("text")),
            }
            if links:
                page["links"] = result.get("links", [])
            pages.append(page)
        return json.dumps({"results": pages, "errors": data.get("errors", [])})

    @staticmethod
    def _fetch_payload(urls: List[str], format: str, links: bool) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"urls": urls, "format": format}
        if links:
            payload["links"] = True
        return payload

    def fetch_pages(
        self, urls: List[str], format: Literal["markdown", "html", "json"] = "markdown", links: bool = False
    ) -> str:
        """Read up to 10 URLs in one call with TinyFish, including pages that need JavaScript, and get each page's
        title and content. Pages that could not be read are listed under "errors". Use it when you already have the URLs.

        Args:
            urls (List[str]): Up to 10 http(s) URLs.
            format (str): "markdown" (default), "html" or "json".
            links (bool): Also return the links found on each page.

        Returns:
            str: JSON with "results" (url, final_url, title, text) and "errors".
        """
        if not urls or len(urls) > 10:
            return json.dumps({"error": "Provide between 1 and 10 URLs"})
        try:
            response = httpx.post(
                FETCH_URL, json=self._fetch_payload(urls, format, links), headers=self._headers(), timeout=120
            )
        except httpx.HTTPError as e:
            return json.dumps({"error": f"TinyFish Fetch request failed: {e}"})
        return self._fetch_result(response, links)

    async def afetch_pages(
        self, urls: List[str], format: Literal["markdown", "html", "json"] = "markdown", links: bool = False
    ) -> str:
        """Read up to 10 URLs in one call with TinyFish, including pages that need JavaScript, and get each page's
        title and content. Pages that could not be read are listed under "errors". Use it when you already have the URLs.

        Args:
            urls (List[str]): Up to 10 http(s) URLs.
            format (str): "markdown" (default), "html" or "json".
            links (bool): Also return the links found on each page.

        Returns:
            str: JSON with "results" (url, final_url, title, text) and "errors".
        """
        if not urls or len(urls) > 10:
            return json.dumps({"error": "Provide between 1 and 10 URLs"})
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    FETCH_URL, json=self._fetch_payload(urls, format, links), headers=self._headers()
                )
        except httpx.HTTPError as e:
            return json.dumps({"error": f"TinyFish Fetch request failed: {e}"})
        return self._fetch_result(response, links)

    # Agent

    def _agent_payload(self, url: str, goal: str, output_schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"url": url, "goal": goal, "api_integration": "agno"}
        if output_schema:
            payload["output_schema"] = output_schema
        if self.browser_profile:
            payload["browser_profile"] = self.browser_profile
        if self.proxy_country_code:
            payload["proxy_config"] = {"enabled": True, "country_code": self.proxy_country_code}
        if self.use_profile:
            payload["use_profile"] = True
            if self.profile_id:
                payload["profile_id"] = self.profile_id
        return payload

    @staticmethod
    def _agent_result(response: httpx.Response) -> str:
        if response.status_code >= 300:
            return TinyFishTools._error("Agent", response)
        data = response.json()
        return json.dumps({key: data.get(key) for key in ("run_id", "status", "result", "error", "num_of_steps")})

    def run_web_agent(self, url: str, goal: str, output_schema: Optional[Dict[str, Any]] = None) -> str:
        """Give TinyFish a goal and a URL. A web agent runs a real browser to click, fill forms and work through
        multi-step flows on that site, then returns a structured result. Use it for tasks that search or page reading
        cannot do: forms, filters, pagination, data behind interaction. Runs can take minutes.

        Args:
            url (str): The website the agent starts on.
            goal (str): What to do, in plain language. Name the exact fields to return.
            output_schema (Optional[Dict[str, Any]]): Optional JSON Schema object the result must follow.

        Returns:
            str: JSON with run_id, status (COMPLETED or FAILED), result, error and num_of_steps.
        """
        try:
            response = httpx.post(
                AGENT_URL,
                json=self._agent_payload(url, goal, output_schema),
                headers=self._headers(),
                timeout=self.agent_timeout,
            )
        except httpx.TimeoutException:
            return json.dumps({"error": f"TinyFish Agent did not finish within {self.agent_timeout} seconds"})
        except httpx.HTTPError as e:
            return json.dumps({"error": f"TinyFish Agent request failed: {e}"})
        return self._agent_result(response)

    async def arun_web_agent(self, url: str, goal: str, output_schema: Optional[Dict[str, Any]] = None) -> str:
        """Give TinyFish a goal and a URL. A web agent runs a real browser to click, fill forms and work through
        multi-step flows on that site, then returns a structured result. Use it for tasks that search or page reading
        cannot do: forms, filters, pagination, data behind interaction. Runs can take minutes.

        Args:
            url (str): The website the agent starts on.
            goal (str): What to do, in plain language. Name the exact fields to return.
            output_schema (Optional[Dict[str, Any]]): Optional JSON Schema object the result must follow.

        Returns:
            str: JSON with run_id, status (COMPLETED or FAILED), result, error and num_of_steps.
        """
        try:
            async with httpx.AsyncClient(timeout=self.agent_timeout) as client:
                response = await client.post(
                    AGENT_URL, json=self._agent_payload(url, goal, output_schema), headers=self._headers()
                )
        except httpx.TimeoutException:
            return json.dumps({"error": f"TinyFish Agent did not finish within {self.agent_timeout} seconds"})
        except httpx.HTTPError as e:
            return json.dumps({"error": f"TinyFish Agent request failed: {e}"})
        return self._agent_result(response)

    # Browser

    def _session_body(self) -> Dict[str, Any]:
        return {"proxy_config": {"country_code": self.proxy_country_code}} if self.proxy_country_code else {}

    def _store_session(self, response: httpx.Response) -> None:
        response.raise_for_status()
        session = response.json()
        self._session_id = session["session_id"]
        self._cdp_url = session["cdp_url"]
        log_debug(f"Created TinyFish browser session {self._session_id}")

    def _ensure_session(self) -> str:
        if not self._cdp_url:
            self._store_session(httpx.post(BROWSER_URL, json=self._session_body(), headers=self._headers(), timeout=90))
        return self._cdp_url  # type: ignore[return-value]

    async def _aensure_session(self) -> str:
        if not self._cdp_url:
            async with httpx.AsyncClient(timeout=90) as client:
                self._store_session(await client.post(BROWSER_URL, json=self._session_body(), headers=self._headers()))
        return self._cdp_url  # type: ignore[return-value]

    def _initialize_browser(self) -> None:
        if self._page is not None:
            return
        try:
            from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
        except ImportError:
            raise ImportError("`playwright` not installed. Please install using `pip install playwright`")
        cdp_url = self._ensure_session()
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.connect_over_cdp(cdp_url)
        context = self._browser.contexts[0] if self._browser.contexts else self._browser.new_context()
        self._page = context.pages[0] if context.pages else context.new_page()

    async def _ainitialize_browser(self) -> None:
        if self._async_page is not None:
            return
        try:
            from playwright.async_api import async_playwright  # type: ignore[import-not-found]
        except ImportError:
            raise ImportError("`playwright` not installed. Please install using `pip install playwright`")
        cdp_url = await self._aensure_session()
        self._async_playwright = await async_playwright().start()
        self._async_browser = await self._async_playwright.chromium.connect_over_cdp(cdp_url)
        contexts = self._async_browser.contexts
        context = contexts[0] if contexts else await self._async_browser.new_context()
        self._async_page = context.pages[0] if context.pages else await context.new_page()

    def _end_session(self) -> None:
        session_id, self._session_id, self._cdp_url = self._session_id, None, None
        if session_id:
            try:
                httpx.delete(f"{BROWSER_URL}/{session_id}", headers=self._headers(), timeout=30)
            except httpx.HTTPError as e:
                log_error(f"Could not end TinyFish browser session {session_id}: {e}")

    def _cleanup(self) -> None:
        if self._browser is not None:
            self._browser.close()
        if self._playwright is not None:
            self._playwright.stop()
        self._playwright = self._browser = self._page = None

    async def _acleanup(self) -> None:
        if self._async_browser is not None:
            await self._async_browser.close()
        if self._async_playwright is not None:
            await self._async_playwright.stop()
        self._async_playwright = self._async_browser = self._async_page = None

    def browser_navigate_to(self, url: str) -> str:
        """Open a URL in the TinyFish remote browser (a cloud Chromium). Starts a browser session if none is open.

        Args:
            url (str): The URL to open.

        Returns:
            str: JSON with the page title and final URL.
        """
        try:
            self._initialize_browser()
            self._page.goto(url, wait_until="load")
            return json.dumps({"status": "complete", "title": self._page.title(), "url": self._page.url})
        except ImportError:
            raise
        except Exception as e:
            self._cleanup()
            self._end_session()
            return json.dumps({"error": f"Could not open {url}: {e}"})

    async def abrowser_navigate_to(self, url: str) -> str:
        """Open a URL in the TinyFish remote browser (a cloud Chromium). Starts a browser session if none is open.

        Args:
            url (str): The URL to open.

        Returns:
            str: JSON with the page title and final URL.
        """
        try:
            await self._ainitialize_browser()
            await self._async_page.goto(url, wait_until="load")
            return json.dumps(
                {"status": "complete", "title": await self._async_page.title(), "url": self._async_page.url}
            )
        except ImportError:
            raise
        except Exception as e:
            await self._acleanup()
            self._end_session()
            return json.dumps({"error": f"Could not open {url}: {e}"})

    def browser_get_page_content(self, as_html: bool = False) -> str:
        """Get the content of the page currently open in the TinyFish remote browser.

        Args:
            as_html (bool): Return raw HTML instead of the visible text. Default is False.

        Returns:
            str: The page's visible text (or HTML).
        """
        if self._page is None:
            return json.dumps({"error": "No page is open. Call browser_navigate_to first."})
        content = self._page.content() if as_html else self._page.inner_text("body")
        return self._truncate(content)

    async def abrowser_get_page_content(self, as_html: bool = False) -> str:
        """Get the content of the page currently open in the TinyFish remote browser.

        Args:
            as_html (bool): Return raw HTML instead of the visible text. Default is False.

        Returns:
            str: The page's visible text (or HTML).
        """
        if self._async_page is None:
            return json.dumps({"error": "No page is open. Call browser_navigate_to first."})
        content = await self._async_page.content() if as_html else await self._async_page.inner_text("body")
        return self._truncate(content)

    def browser_close_session(self) -> str:
        """Close the TinyFish remote browser session. Call this when you are done browsing.

        Returns:
            str: JSON with the closure status.
        """
        self._cleanup()
        self._end_session()
        return json.dumps({"status": "closed"})

    async def abrowser_close_session(self) -> str:
        """Close the TinyFish remote browser session. Call this when you are done browsing.

        Returns:
            str: JSON with the closure status.
        """
        await self._acleanup()
        self._end_session()
        return json.dumps({"status": "closed"})
