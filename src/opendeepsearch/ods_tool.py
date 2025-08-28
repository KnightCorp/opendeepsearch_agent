from typing import Optional, Literal
import yfinance as yf
from smolagents import Tool
from opendeepsearch.ods_agent import OpenDeepSearchAgent
from youtube_transcript_api import YouTubeTranscriptApi
from googleapiclient.discovery import build
from bs4 import BeautifulSoup
import whois
import os
import requests

class OpenDeepSearchTool(Tool):
    name = "web_search"
    description = """
    Performs web search based on your query (think a Google search) then returns the final answer that is processed by an llm."""
    inputs = {
        "query": {
            "type": "string",
            "description": "The search query to perform",
        },
    }
    output_type = "string"

    def __init__(
        self,
        model_name: Optional[str] = None,
        reranker: str = "infinity",
        search_provider: Literal["serper", "searxng"] = "serper",
        serper_api_key: Optional[str] = None,
        searxng_instance_url: Optional[str] = None,
        searxng_api_key: Optional[str] = None
    ):
        super().__init__()
        self.search_model_name = model_name  # LiteLLM model name
        self.reranker = reranker
        self.search_provider = search_provider
        self.serper_api_key = serper_api_key
        self.searxng_instance_url = searxng_instance_url
        self.searxng_api_key = searxng_api_key

    def forward(self, query: str):
        answer = self.search_tool.ask_sync(query, max_sources=2, pro_mode=True)
        return answer

    def setup(self):
        self.search_tool = OpenDeepSearchAgent(
            self.search_model_name,
            reranker=self.reranker,
            search_provider=self.search_provider,
            serper_api_key=self.serper_api_key,
            searxng_instance_url=self.searxng_instance_url,
            searxng_api_key=self.searxng_api_key
        )

class YahooFinanceTool(Tool):
    name = "yahoo_finance"
    description = "Fetches stock data (price, volume, high, low, company info) from Yahoo Finance."
    inputs = {
        "ticker": {
            "type": "string",
            "description": "Stock ticker symbol (e.g., AAPL, TSLA, MSFT)"
        }
    }
    output_type = "string"

    def forward(self, ticker: str):
        try:
            stock = yf.Ticker(ticker)
            data = stock.history(period="1d").tail(1)
            if data.empty:
                return f"No data found for {ticker}"
            
            price = data["Close"].iloc[0]
            high = data["High"].iloc[0]
            low = data["Low"].iloc[0]
            volume = int(data["Volume"].iloc[0])
            
            return f"{ticker} → Price: {price:.2f}, High: {high:.2f}, Low: {low:.2f}, Volume: {volume}"
        except Exception as e:
            return f"Error fetching data for {ticker}: {str(e)}"


class BlueskyMCP(Tool):
    name = "bluesky_context"
    description = "Fetches posts and timeline context from Bluesky social network."
    inputs = {
        "limit": {
            "type": "integer",
            "description": "Number of posts to fetch from timeline",
            "nullable": True
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.base_url = "https://bsky.social/xrpc"
        self.token = os.getenv("BLUESKY_API_KEY")  # app password from .env

    def forward(self, limit: int = 5):
        if not self.token:
            return "Error: BLUESKY_API_KEY not set in environment variables."
        
        headers = {"Authorization": f"Bearer {self.token}"}
        url = f"{self.base_url}/app.bsky.feed.getTimeline?limit={limit}"
        
        try:
            response = requests.get(url, headers=headers)
            if response.status_code == 200:
                posts = response.json().get("feed", [])
                if not posts:
                    return "No posts found."
                
                summaries = []
                for post in posts:
                    try:
                        text = post["post"]["record"].get("text", "")
                        author = post["post"]["author"].get("handle", "unknown")
                        summaries.append(f"@{author}: {text}")
                    except Exception:
                        continue
                
                return "\n".join(summaries[:limit])
            else:
                return f"Error: {response.status_code} → {response.text}"
        
        except Exception as e:
            return f"Request failed: {str(e)}"

class YouTubeMCP(Tool):
    name = "youtube_mcp"
    description = "Fetch data from YouTube (search, video details, transcripts)."

    inputs = {
        "query": {"type": "string", "description": "Search query or video ID"},
        "action": {
            "type": "string",
            "description": "Action to perform: search | details | transcript",
            "enum": ["search", "details", "transcript"]
        },
        "limit": {
            "type": "integer",
            "description": "Max number of results",
            "default": 5,
            "nullable": True
        }
    }

    output_type = "string"   # 🔹 required for smolagents

    def __init__(self):
        super().__init__()
        self.api_key = os.getenv("YOUTUBE_API_KEY")
        if not self.api_key:
            raise ValueError("Set YOUTUBE_API_KEY in your .env file")
        self.youtube = build("youtube", "v3", developerKey=self.api_key)

    def forward(self, query, action, limit=5):
        if action == "search":
            req = self.youtube.search().list(
                q=query, part="snippet", maxResults=limit
            )
            res = req.execute()
            return "\n".join(
                [f"{item['id'].get('videoId','?')} → {item['snippet']['title']}" for item in res["items"]]
            )

        elif action == "details":
            req = self.youtube.videos().list(
                part="snippet,statistics", id=query
            )
            res = req.execute()
            video = res["items"][0]
            snippet = video["snippet"]
            stats = video["statistics"]
            return (
                f"Title: {snippet['title']}\n"
                f"Description: {snippet['description'][:200]}...\n"
                f"Views: {stats.get('viewCount','0')}, Likes: {stats.get('likeCount','0')}, Comments: {stats.get('commentCount','0')}"
            )

        elif action == "transcript":
            transcript = YouTubeTranscriptApi.get_transcript(query)
            return " ".join([t["text"] for t in transcript])

        return "Invalid action"

class NaverSearchMCP(Tool):
    name = "naver_search"
    description = "Search the web using Naver API (supports blogs, news, or web docs)."
    inputs = {"query":{
            "type": "string",   # ✅ earlier it was expecting dict, now it's string
            "description": "Search query for Naver"
        } 
              }
    output_type = "string"

    def __init__(self, search_type="news"):
        """
        search_type can be: 'news', 'blog', or 'webkr'
        """
        super().__init__()
        self.client_id = os.getenv("NAVER_CLIENT_ID")
        self.client_secret = os.getenv("NAVER_CLIENT_SECRET")
        self.search_type = search_type

    def forward(self, query: str) -> str:
        if not self.client_id or not self.client_secret:
            return "Error: NAVER_CLIENT_ID and NAVER_CLIENT_SECRET must be set as environment variables."

        url = f"https://openapi.naver.com/v1/search/{self.search_type}.json"
        headers = {
            "X-Naver-Client-Id": self.client_id,
            "X-Naver-Client-Secret": self.client_secret,
        }
        params = {"query": query, "display": 5}

        try:
            resp = requests.get(url, headers=headers, params=params)
            resp.raise_for_status()
            data = resp.json()

            if "items" not in data or not data["items"]:
                return "No results found."

            results = [f"{item['title']} - {item['link']}" for item in data["items"]]
            return "\n".join(results)

        except requests.exceptions.RequestException as e:
            return f"Request Error: {str(e)}"
        except Exception as e:
            return f"Unexpected Error: {str(e)}"


class CoreSignalMCP(Tool):
    name = "coresignal_search"
    description = "Query company, employee, or job data using CoreSignal API."
    inputs = {
        "query": {
            "type": "string",
            "description": "Search query for CoreSignal (e.g., company name, job title, etc.)"
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.api_key = os.getenv("CORESIGNAL_API_KEY")  # set in .env

    def forward(self, query: str) -> str:
        """
        Example CoreSignal query:
        Search companies by keyword (like 'AI', 'Google', 'Fintech')
        Docs: https://docs.coresignal.com/
        """
        url = "https://api.coresignal.com/company/search"  
        headers = {"Authorization": f"Bearer {self.api_key}"}
        params = {"keyword": query, "size": 5}  # fetch top 5

        resp = requests.get(url, headers=headers, params=params)
        if resp.status_code == 200:
            data = resp.json()
            results = []
            for item in data.get("data", []):
                name = item.get("name", "N/A")
                industry = item.get("industry", "N/A")
                employees = item.get("employee_count", "N/A")
                results.append(f"{name} | Industry: {industry} | Employees: {employees}")
            return "\n".join(results) if results else "No results found."
        else:
            return f"Error: {resp.status_code}, {resp.text}"


class FulcraMCP(Tool):
    name = "fulcra_search"
    description = "Search or query structured business and market intelligence data using Fulcra API."
    inputs = {
        "query": {
            "type": "string",
            "description": "The search query for Fulcra (e.g., company name, domain, or keyword)."
        },
        "limit": {
            "type": "integer",
            "description": "Number of results to fetch (default=5).",
            "nullable": True
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.api_key = os.getenv("FULCRA_API_KEY")  # store in .env or env variables
        self.base_url = "https://api.fulcra.ai/v1/search"  # ✅ sample base, adjust to actual Fulcra API

    def forward(self, query: str, limit: int = 5) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        params = {"q": query, "limit": limit}

        resp = requests.get(self.base_url, headers=headers, params=params)

        if resp.status_code == 200:
            data = resp.json()
            if "results" in data:
                results = [
                    f"{item.get('name', 'N/A')} - {item.get('url', 'N/A')}"
                    for item in data["results"]
                ]
                return "\n".join(results)
            else:
                return "No results found."
        else:
            return f"Error: {resp.status_code}, {resp.text}"
        

class ScrapelessMCP(Tool):
    name = "scrapeless_search"
    description = "Scrape and extract structured data from web pages using Scrapeless API."
    inputs = {
        "url": {
            "type": "string",
            "description": "Target URL to scrape."
        },
        "selector": {
            "type": "string",
            "description": "CSS selector or pattern to extract data."
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.api_key = os.getenv("SCRAPELESS_API_KEY")

    def forward(self, url: str, selector: str) -> str:
        api_url = "https://api.scrapeless.io/extract"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "url": url,
            "selector": selector
        }

        resp = requests.post(api_url, headers=headers, json=payload)
        if resp.status_code == 200:
            data = resp.json()
            # Example: extract all matches
            results = [item.get("text", "") for item in data.get("results", [])]
            return "\n".join(results) if results else "No results found."
        else:
            return f"Error {resp.status_code}: {resp.text}"


class GraphlitMCP(Tool):
    name = "graphlit_search"
    description = "Search and retrieve insights from Graphlit (knowledge graphs, documents, semantic search)."
    inputs = {
        "query": {
            "type": "string",
            "description": "Search query for Graphlit semantic/knowledge search"
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.api_key = os.getenv("GRAPHLIT_API_KEY")  # ✅ Set in env

    def forward(self, query: str) -> str:
        url = "https://api.graphlit.io/v1/search"   # adjust endpoint if needed
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "query": query,
            "limit": 5
        }

        resp = requests.post(url, headers=headers, json=payload)
        if resp.status_code == 200:
            data = resp.json()
            # Graphlit usually returns "results" with "title", "summary", "url"
            results = [
                f"{item.get('title', 'No Title')} - {item.get('url', '')}\n{item.get('summary', '')}"
                for item in data.get("results", [])
            ]
            return "\n\n".join(results) if results else "No results found."
        else:
            return f"Error: {resp.status_code}, {resp.text}"
        

class LinkedInMCP(Tool):
    name = "linkedin_mcp"
    description = "Fetch LinkedIn profile, company, or job data"
    inputs = {
        "query": {
            "type": "string",
            "description": "The LinkedIn search query (profile name, company name, or job title)"
        },
        "search_type": {
            "type": "string",
            "description": "Type of search: 'profile', 'company', 'job'",
        }
    }
    output_type = "string"

    def forward(self, query: str, search_type: str) -> str:
        """
        Call LinkedIn API or Proxy API depending on search_type
        """
        # 🔑 You need a valid API Key (Proxycurl / Scrapeless / LinkedIn Developer OAuth)
        api_key = os.getenv("LINKEDIN_API_KEY")

        if not api_key:
            return "Error: LINKEDIN_API_KEY not set in environment variables."

        headers = {"Authorization": f"Bearer {api_key}"}

        # Example using Proxycurl (you can replace with LinkedIn official API or Scrapeless)
        if search_type == "profile":
            url = f"https://nubela.co/proxycurl/api/v2/linkedin?url={query}"
        elif search_type == "company":
            url = f"https://nubela.co/proxycurl/api/linkedin/company?url={query}"
        elif search_type == "job":
            url = f"https://nubela.co/proxycurl/api/linkedin/job?url={query}"
        else:
            return "Invalid search_type. Use 'profile', 'company', or 'job'."

        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code == 200:
                return resp.text
            else:
                return f"LinkedIn API error {resp.status_code}: {resp.text}"
        except Exception as e:
            return f"Error fetching LinkedIn data: {str(e)}"


class FacebookAdsLibraryMCP(Tool):
    name = "facebook_ads_library_mcp"
    description = "Search advertisements from Facebook Ads Library"
    inputs = {
        "query": {
            "type": "string",
            "description": "Search keyword for ads (e.g., brand name, product, topic)"
        },
        "ad_type": {
            "type": "string",
            "description": "Type of ad (POLITICAL_AND_ISSUE_ADS or ALL_ADS)",
            "default": "ALL_ADS",
            "nullable": True
        },
        "country": {
            "type": "string",
            "description": "Country code (e.g., 'US', 'IN')",
            "default": "US",
            "nullable": True
        },
        "limit": {
            "type": "integer",
            "description": "Number of ads to fetch",
            "default": 5,
            "nullable":True
        }
    }
    output_type = "string"

    def forward(self, query: str, ad_type: str = "ALL_ADS", country: str = "US", limit: int = 5) -> str:
        access_token = os.getenv("FACEBOOK_ACCESS_TOKEN")  # 🔑 Add your FB Ads API token here
        url = "https://graph.facebook.com/v19.0/ads_archive"

        params = {
            "search_terms": query,
            "ad_type": ad_type,
            "ad_reached_countries": [country],
            "fields": "ad_creative_body,ad_snapshot_url,page_name",
            "limit": limit,
            "access_token": access_token
        }

        response = requests.get(url, params=params)

        if response.status_code == 200:
            data = response.json().get("data", [])
            if not data:
                return f"No ads found for '{query}' in {country}."
            
            ads_info = []
            for ad in data:
                ads_info.append(f"Page: {ad.get('page_name')}\nText: {ad.get('ad_creative_body')}\nURL: {ad.get('ad_snapshot_url')}\n")
            
            return "\n---\n".join(ads_info[:limit])
        else:
            return f"Error: {response.status_code} - {response.text}"


class WhatsAppMCP(Tool):
    name = "whatsapp_mcp"
    description = "Send WhatsApp messages using WhatsApp Cloud API"
    inputs = {
        "to": {
            "type": "string",
            "description": "Recipient WhatsApp phone number in international format (e.g., +14151234567)"
        },
        "message": {
            "type": "string",
            "description": "Message text to send via WhatsApp"
        }
    }
    output_type = "string"

    def forward(self, to: str, message: str) -> str:
        """
        Send a WhatsApp message using the Cloud API
        """
        phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
        api_token = os.getenv("WHATSAPP_API_TOKEN")

        if not phone_number_id or not api_token:
            return "❌ Error: WHATSAPP_PHONE_NUMBER_ID or WHATSAPP_API_TOKEN not set in environment variables."

        url = f"https://graph.facebook.com/v17.0/{phone_number_id}/messages"
        headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json"
        }
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "text",
            "text": {"body": message}
        }

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=15)
            if resp.status_code == 200:
                return f"✅ Message sent to {to}: {message}"
            elif resp.status_code == 400:
                return f"❌ Bad Request: {resp.json().get('error', {}).get('message', resp.text)}"
            elif resp.status_code == 401:
                return "❌ Unauthorized: Invalid or expired API token."
            elif resp.status_code == 403:
                return "❌ Forbidden: Check WhatsApp Business permissions."
            elif resp.status_code == 404:
                return "❌ Not Found: Invalid phone number ID or endpoint."
            else:
                return f"❌ WhatsApp API error {resp.status_code}: {resp.text}"
        except requests.exceptions.Timeout:
            return "❌ Error: Request timed out."
        except requests.exceptions.ConnectionError:
            return "❌ Error: Network connection failed."
        except Exception as e:
            return f"❌ Exception occurred: {str(e)}"
        

class OmniSearchMCP(Tool):
    name = "omni_search_mcp"
    description = "Perform an omni search across web sources using Omni Search API"
    inputs = {
        "query": {
            "type": "string",
            "description": "Search query to retrieve results"
        },
        "limit": {
            "type": "integer",
            "description": "Number of results to fetch (default: 5)",
            "default": 5,
            "nullable":True
        }
    }
    output_type = "string"

    def forward(self, query: str, limit: int = 5) -> str:
        """
        Perform omni search using Omni Search MCP API
        """
        try:
            api_key = os.environ.get("OMNI_SEARCH_API_KEY")
            base_url = os.environ.get("OMNI_SEARCH_BASE_URL", "https://api.omnisearch.ai/v1/search")

            if not api_key:
                return "❌ Missing environment variable: OMNI_SEARCH_API_KEY"

            params = {
                "q": query,
                "limit": limit
            }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json"
            }

            response = requests.get(base_url, headers=headers, params=params, timeout=15)

            if response.status_code == 200:
                data = response.json()
                results = data.get("results", [])

                if not results:
                    return f"🔍 No results found for query: {query}"

                # Format results nicely
                formatted = "\n".join(
                    [f"{i+1}. {item.get('title','(no title)')} - {item.get('url','')}"
                     for i, item in enumerate(results[:limit])]
                )
                return f"🔎 Omni Search Results for '{query}':\n{formatted}"

            return f"❌ Failed {response.status_code}: {response.text}"

        except requests.exceptions.Timeout:
            return "⏳ Request timed out while querying Omni Search API."
        except requests.exceptions.RequestException as e:
            return f"❌ Network error: {str(e)}"
        except Exception as e:
            return f"⚠️ Unexpected error: {str(e)}"
        

class GitHubMCP(Tool):
    name = "github_mcp"
    description = "Interact with GitHub repositories: fetch repos, issues, PRs, and create issues."
    inputs = {
        "action": {
            "type": "string",
            "description": "Action to perform: 'get_repos', 'get_issues', 'get_prs', 'create_issue'"
        },
        "owner": {
            "type": "string",
            "description": "GitHub owner/org username (required for repos, issues, prs, create_issue)"
        },
        "repo": {
            "type": "string",
            "description": "Repository name (required for issues, prs, create_issue)",
            "optional": True,
            "nullable": True
        },
        "title": {
            "type": "string",
            "description": "Issue title (only for create_issue)",
            "optional": True,
            "nullable": True
        },
        "body": {
            "type": "string",
            "description": "Issue body/description (only for create_issue)",
            "optional": True,
            "nullable": True
        }
    }
    output_type = "string"

    def forward(self, action: str, owner: str, repo: str = None, title: str = None, body: str = None) -> str:
        """
        Perform GitHub API actions using Personal Access Token
        """
        token = os.environ.get("GITHUB_API_TOKEN")
        if not token:
            return "❌ Missing GitHub API token. Set GITHUB_API_TOKEN in environment variables."

        headers = {
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github.v3+json"
        }

        base_url = "https://api.github.com"

        try:
            if action == "get_repos":
                url = f"{base_url}/users/{owner}/repos"
                response = requests.get(url, headers=headers)
                response.raise_for_status()
                repos = [r["name"] for r in response.json()]
                return f"📂 Repositories for {owner}: {repos}"

            elif action == "get_issues":
                if not repo:
                    return "❌ 'repo' is required for get_issues"
                url = f"{base_url}/repos/{owner}/{repo}/issues"
                response = requests.get(url, headers=headers)
                response.raise_for_status()
                issues = [f"#{i['number']}: {i['title']}" for i in response.json()]
                return f"🐛 Issues in {owner}/{repo}: {issues}"

            elif action == "get_prs":
                if not repo:
                    return "❌ 'repo' is required for get_prs"
                url = f"{base_url}/repos/{owner}/{repo}/pulls"
                response = requests.get(url, headers=headers)
                response.raise_for_status()
                prs = [f"PR #{p['number']}: {p['title']}" for p in response.json()]
                return f"🔀 Pull Requests in {owner}/{repo}: {prs}"

            elif action == "create_issue":
                if not repo or not title:
                    return "❌ 'repo' and 'title' are required for create_issue"
                url = f"{base_url}/repos/{owner}/{repo}/issues"
                payload = {"title": title, "body": body or ""}
                response = requests.post(url, headers=headers, json=payload)
                response.raise_for_status()
                issue = response.json()
                return f"✅ Created issue #{issue['number']} in {owner}/{repo}: {issue['title']}"

            else:
                return f"❌ Unknown action: {action}"

        except requests.exceptions.RequestException as e:
            return f"❌ GitHub API error: {str(e)}"
        


class BrowserMCP(Tool):
    name = "browser_mcp"
    description = "Browse a webpage, fetch HTML/text, and extract links"
    inputs = {
        "url": {
            "type": "string",
            "description": "The webpage URL to fetch"
        },
        "mode": {
            "type": "string",
            "description": "Mode of browsing: 'html', 'text', or 'links'",
            "default": "text",
            "nullable": True
        }
    }
    output_type = "string"

    def forward(self, url: str, mode: str = "text") -> str:
        """
        Browse a webpage and return HTML, text content, or links
        """
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            return f"❌ Failed to fetch {url}: {str(e)}"

        soup = BeautifulSoup(response.text, "html.parser")

        if mode == "html":
            return soup.prettify()[:4000]  # limit size
        elif mode == "links":
            links = [a.get("href") for a in soup.find_all("a", href=True)]
            return "\n".join(links[:50]) if links else "No links found."
        else:  # default = text
            text = soup.get_text(separator="\n", strip=True)
            return text[:4000]  # limit size


class BrowserBaseMCP(Tool):
    name = "browserbase_mcp"
    description = "Control headless browser sessions using Browserbase API (open pages, run scripts, take screenshots)"
    inputs = {
        "session_id": {
            "type": "string",
            "description": "Existing Browserbase session ID (leave empty to create a new one)",
            "nullable":True
        },
        "action": {
            "type": "string",
            "description": "Browser action: create_session | navigate | evaluate | screenshot | close_session",
            "nullable":True
        },
        "url": {
            "type": "string",
            "description": "URL to navigate (required for 'navigate' action)",
            "optional": True,
            "nullable":True
        },
        "script": {
            "type": "string",
            "description": "JS code to evaluate inside the browser (required for 'evaluate' action)",
            "optional": True,
            "nullable":True
        }
    }
    output_type = "string"

    def forward(self, session_id: str = "", action: str = "create_session", url: str = "", script: str = "") -> str:
        """
        Perform browser actions using Browserbase API.
        """
        base_url = "https://api.browserbase.com/v1"
        headers = {
            "Authorization": f"Bearer {os.environ['BROWSERBASE_API_KEY']}",
            "Content-Type": "application/json"
        }

        try:
            # 1. Create new session
            if action == "create_session":
                resp = requests.post(f"{base_url}/sessions", headers=headers, json={"projectId": os.environ["BROWSERBASE_PROJECT_ID"]})
                resp.raise_for_status()
                data = resp.json()
                return f"✅ New session created: {data}"

            # 2. Navigate to URL
            elif action == "navigate":
                if not session_id or not url:
                    return "❌ session_id and url are required for navigation"
                resp = requests.post(f"{base_url}/sessions/{session_id}/navigate", headers=headers, json={"url": url})
                resp.raise_for_status()
                return f"🌍 Navigated to {url} in session {session_id}"

            # 3. Evaluate JS
            elif action == "evaluate":
                if not session_id or not script:
                    return "❌ session_id and script are required for evaluate"
                resp = requests.post(f"{base_url}/sessions/{session_id}/evaluate", headers=headers, json={"script": script})
                resp.raise_for_status()
                return f"📝 JS Result: {resp.json()}"

            # 4. Screenshot
            elif action == "screenshot":
                if not session_id:
                    return "❌ session_id is required for screenshot"
                resp = requests.get(f"{base_url}/sessions/{session_id}/screenshot", headers=headers)
                resp.raise_for_status()
                # Save screenshot to file
                with open("screenshot.png", "wb") as f:
                    f.write(resp.content)
                return f"📸 Screenshot saved as screenshot.png (session {session_id})"

            # 5. Close session
            elif action == "close_session":
                if not session_id:
                    return "❌ session_id is required to close"
                resp = requests.delete(f"{base_url}/sessions/{session_id}", headers=headers)
                resp.raise_for_status()
                return f"🛑 Session {session_id} closed."

            else:
                return f"❌ Unknown action {action}"

        except requests.exceptions.RequestException as e:
            return f"⚠️ Browserbase API Error: {str(e)}"
        except Exception as e:
            return f"⚠️ Unexpected Error: {str(e)}"
        


class WhoIsMCP(Tool):
    name = "whois_mcp"
    description = "Fetch WHOIS information for a given domain"
    inputs = {
        "domain": {
            "type": "string",
            "description": "The domain name to look up (e.g., 'openai.com')"
        }
    }
    output_type = "string"

    def forward(self, domain: str) -> str:
        """
        Perform WHOIS lookup for a domain
        """
        try:
            result = whois.whois(domain)

            if not result:
                return f"⚠️ No WHOIS information found for {domain}"

            # Format useful fields
            info = []
            if result.domain_name:
                info.append(f"🌐 Domain: {result.domain_name}")
            if result.registrar:
                info.append(f"🏢 Registrar: {result.registrar}")
            if result.creation_date:
                info.append(f"📅 Created: {result.creation_date}")
            if result.expiration_date:
                info.append(f"⌛ Expires: {result.expiration_date}")
            if result.name_servers:
                info.append(f"🖥️ Name Servers: {', '.join(result.name_servers)}")

            return "\n".join(info) if info else f"ℹ️ WHOIS data found but no key fields for {domain}"

        except Exception as e:
            return f"❌ WHOIS lookup failed for {domain}: {str(e)}"
