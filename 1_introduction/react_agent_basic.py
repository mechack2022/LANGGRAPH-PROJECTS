import warnings
import os

# Suppress all warnings at the top
warnings.filterwarnings('ignore')
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GLOG_minloglevel'] = '2'

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_community.tools import TavilySearchResults  # Old version
from langchain.agents import initialize_agent, tool
import datetime

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

search_tool = TavilySearchResults(max_results=5)

@tool
def get_system_time(query: str) -> str:
    """Return the current date and time in specified format. Input is ignored."""
    current_time = datetime.datetime.now()
    formatted_time = current_time.strftime("%Y-%m-%d %H:%M:%S")
    return formatted_time   

tools = [search_tool, get_system_time]

agent = initialize_agent(tools=tools, llm=model, agent="zero-shot-react-description", verbose=True)
result = agent.invoke("When was last spaceX's launch and how many days ago was that from this instant?")
print("\nResult:")
print(result)