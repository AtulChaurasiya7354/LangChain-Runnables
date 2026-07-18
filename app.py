import os
import streamlit as st
from dotenv import load_dotenv
import requests

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from tavily import TavilyClient
from langchain.agents import create_agent

load_dotenv()

# ----------------------------
# Page Config
# ----------------------------

st.set_page_config(
    page_title="🌍 City AI Assistant",
    page_icon="🤖",
    layout="wide"
)

# ----------------------------
# Sidebar
# ----------------------------

st.sidebar.title("⚙️ Settings")

approve_tools = st.sidebar.checkbox(
    "Auto Approve Tool Calls",
    value=True
)

st.sidebar.markdown("---")

st.sidebar.info(
"""
This assistant can:

✅ Weather

✅ Latest News

Powered by LangChain + Mistral + Tavily
"""
)

# ----------------------------
# Tools
# ----------------------------

@tool
def get_weather(city: str):
    """Get current weather."""

    api_key = os.getenv("OPENWEATHER_API_KEY")

    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={api_key}&units=metric"

    response = requests.get(url).json()

    if str(response.get("cod")) != "200":
        return "Weather not found."

    temp = response["main"]["temp"]
    desc = response["weather"][0]["description"]

    return f"Weather in {city}: {temp}°C, {desc}"


tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city: str):
    """Latest news."""

    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=3
    )

    results = response.get("results", [])

    if not results:
        return "No news found."

    output = ""

    for i, r in enumerate(results, 1):

        output += f"""
### {i}. {r['title']}

{r['content']}

🔗 {r['url']}

---

"""

    return output

# ----------------------------
# LLM
# ----------------------------

llm = ChatMistralAI(
    model="mistral-small-2506"
)

agent = create_agent(
    llm,
    tools=[get_weather, get_news],
    system_prompt="You are a helpful city assistant."
)

# ----------------------------
# Chat History
# ----------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🌍 City AI Assistant")

st.caption("Ask me about any Indian city.")

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ----------------------------
# User Input
# ----------------------------

prompt = st.chat_input("Ask anything...")

if prompt:

    st.session_state.messages.append(
        {"role":"user","content":prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = agent.invoke({
                "messages":[
                    {
                        "role":"user",
                        "content":prompt
                    }
                ]
            })

            answer = response["messages"][-1].content

            st.markdown(answer)

    st.session_state.messages.append(
        {
            "role":"assistant",
            "content":answer
        }
    )