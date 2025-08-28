from smolagents import CodeAgent, GradioUI, LiteLLMModel
from opendeepsearch import OpenDeepSearchTool
import os
import gradio as gr
from opendeepsearch import YahooFinanceTool
from opendeepsearch import BlueskyMCP
from opendeepsearch import YouTubeMCP
from opendeepsearch import NaverSearchMCP
from opendeepsearch import CoreSignalMCP
from opendeepsearch import FulcraMCP
from opendeepsearch import ScrapelessMCP
from opendeepsearch import GraphlitMCP
from opendeepsearch import LinkedInMCP
from opendeepsearch import FacebookAdsLibraryMCP, BrowserMCP, BrowserBaseMCP
from opendeepsearch import WhatsAppMCP, OmniSearchMCP, GitHubMCP, WhoIsMCP
from dotenv import load_dotenv
import argparse

# Load environment variables
load_dotenv()

# Add command line argument parsing
parser = argparse.ArgumentParser(description='Run the Gradio demo with custom models')
parser.add_argument('--model-name',
                   default=os.getenv("LITELLM_SEARCH_MODEL_ID", os.getenv("LITELLM_MODEL_ID", "openrouter/google/gemini-2.0-flash-001")),
                   help='Model name for search')
parser.add_argument('--orchestrator-model',
                   default=os.getenv("LITELLM_ORCHESTRATOR_MODEL_ID", os.getenv("LITELLM_MODEL_ID", "openrouter/google/gemini-2.0-flash-001")),
                   help='Model name for orchestration')
parser.add_argument('--reranker',
                   choices=['jina', 'infinity'],
                   default='jina',
                   help='Reranker to use (jina or infinity)')
parser.add_argument('--search-provider',
                   choices=['serper', 'searxng'],
                   default='serper',
                   help='Search provider to use (serper or searxng)')
parser.add_argument('--searxng-instance',
                   help='SearXNG instance URL (required if search-provider is searxng)')
parser.add_argument('--searxng-api-key',
                   help='SearXNG API key (optional)')
parser.add_argument('--serper-api-key',
                   help='Serper API key (optional, will use SERPER_API_KEY env var if not provided)')
parser.add_argument('--openai-base-url',
                   help='OpenAI API base URL (optional, will use OPENAI_BASE_URL env var if not provided)')
parser.add_argument('--server-port',
                   type=int,
                   default=7860,
                   help='Port to run the Gradio server on')

args = parser.parse_args()

# Validate arguments
if args.search_provider == 'searxng' and not (args.searxng_instance or os.getenv('SEARXNG_INSTANCE_URL')):
    parser.error("--searxng-instance is required when using --search-provider=searxng")

# Set OpenAI base URL if provided via command line
if args.openai_base_url:
    os.environ["OPENAI_BASE_URL"] = args.openai_base_url

# Use the command line arguments
search_tool = OpenDeepSearchTool(
    model_name=args.model_name,
    reranker=args.reranker,
    search_provider=args.search_provider,
    serper_api_key=args.serper_api_key,
    searxng_instance_url=args.searxng_instance,
    searxng_api_key=args.searxng_api_key
)
model = LiteLLMModel(
    model_id=args.orchestrator_model,
    temperature=0.2,
)


yahoo_tool = YahooFinanceTool()
bluesky_tool = BlueskyMCP()
youtube_tool = YouTubeMCP()
naversearch_tool = NaverSearchMCP()
coresignal_tool = CoreSignalMCP()
fulcra_tool = FulcraMCP()
scrapeless_tool = ScrapelessMCP()
graphlit_tool = GraphlitMCP()
linkedin_tool = LinkedInMCP()
facebook_ads_library_tool = FacebookAdsLibraryMCP()
whatsapp_tool = WhatsAppMCP()
omni_search_tool = OmniSearchMCP()
github_tool = GitHubMCP()
browser_tool = BrowserMCP()
browser_base_tool = BrowserBaseMCP()
whois_tool = WhoIsMCP()




# Initialize the agent with the search tool
# agent = CodeAgent(tools=[search_tool, yahoo_tool, bluesky_tool, youtube_tool, naversearch_tool, coresignal_tool, fulcra_tool, scrapeless_tool, graphlit_tool, linkedin_tool, facebook_ads_library_tool, whatsapp_tool, omni_search_tool, github_tool, browser_tool, browser_base_tool, whois_tool], model=model)
agent = CodeAgent(tools=[search_tool],model=model)
agent2 = CodeAgent(tools=[yahoo_tool],model=model)
agent3 = CodeAgent(tools=[bluesky_tool],model=model)
agent4 = CodeAgent(tools=[youtube_tool],model=model)
agent5 = CodeAgent(tools=[naversearch_tool],model=model)
agent6 = CodeAgent(tools=[coresignal_tool],model=model)
agent7 = CodeAgent(tools=[fulcra_tool],model=model)
agent8 = CodeAgent(tools=[scrapeless_tool],model=model)
agent9 = CodeAgent(tools=[graphlit_tool],model=model)
agent10 = CodeAgent(tools=[linkedin_tool],model=model)
agent11 = CodeAgent(tools=[facebook_ads_library_tool],model=model)
agent12 = CodeAgent(tools=[whatsapp_tool],model=model)
agent13 = CodeAgent(tools=[omni_search_tool],model=model)
agent14 = CodeAgent(tools=[github_tool],model=model)
agent15 = CodeAgent(tools=[browser_tool],model=model)
agent16 = CodeAgent(tools=[browser_base_tool],model=model)
agent17 = CodeAgent(tools=[whois_tool],model=model)


gr_ui = GradioUI(agent=agent,
                agent_yahoo = agent2,
                agent_bluesky= agent3,
                agent_youtube= agent4,
                agent_naversearch= agent5,
                agent_coresignal= agent6,
                agent_fulcra= agent7,
                agent_scrapeless= agent8,
                agent_graphlit= agent9,
                agent_linkedin= agent10,
                agent_facebook_ads_library= agent11,
                agent_whatsapp= agent12,
                agent_omni_search= agent13,
                agent_github= agent14,
                agent_browser= agent15,
                agent_browser_base = agent16,
                agent_whois= agent17)


# Add a name when initializing GradioUI
gr_ui.launch(server_name="127.0.0.1", server_port=args.server_port, share=True)
# GradioUI(agent).launch(server_name="0.0.0.0", server_port=args.server_port)
