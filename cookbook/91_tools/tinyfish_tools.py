"""
TinyFish Tools
=============================

Search the web, read pages, run a web agent on a site, and drive a remote browser with TinyFish.

Set TINYFISH_API_KEY (create one at https://agent.tinyfish.ai/api-keys).
The browser tools also need Playwright: `pip install playwright`. They connect to a
TinyFish cloud browser, so no local browser download is needed.
"""

from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno.tools.tinyfish import TinyFishTools

# ---------------------------------------------------------------------------
# Create Agents
# ---------------------------------------------------------------------------

# Search, fetch and the web agent are on by default.
research_agent = Agent(
    model=OpenAIResponses(id="gpt-5.6-luna"),
    tools=[TinyFishTools()],
    instructions=[
        "Use search_web to find sources and fetch_pages to read them before answering.",
        "Use run_web_agent for tasks that need clicks, forms or several steps on a site.",
        "Cite the URLs you used.",
    ],
    markdown=True,
)

# Only the browser session tools, for step-by-step browsing in a TinyFish cloud browser.
browser_agent = Agent(
    model=OpenAIResponses(id="gpt-5.6-luna"),
    tools=[
        TinyFishTools(
            enable_search=False,
            enable_fetch=False,
            enable_agent=False,
            enable_browser=True,
        )
    ],
    instructions=["Close the browser session when you are done."],
    markdown=True,
)

# ---------------------------------------------------------------------------
# Run Agents
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    research_agent.print_response(
        "What are the three most recent releases of the agno Python package and what did each change? "
        "Read the release notes before answering."
    )

    research_agent.print_response(
        "On https://scrapeme.live/shop, get the names and prices of the first 3 products."
    )

    browser_agent.print_response(
        "Open https://quotes.toscrape.com, return the first 3 quotes and their authors, then go to page 2 "
        "and return its first quote."
    )
