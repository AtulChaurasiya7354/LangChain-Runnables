from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

@tool
def get_text_length(text: str) -> int:
    """Returns the number of characters in a given text"""
    return len(text)

llm = ChatMistralAI(model="mistral-small-2506")
llm_with_tools = llm.bind_tools([get_text_length])

messages = [
    HumanMessage(content="How many characters are there in the word 'LangChain'?")
]

ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

if ai_msg.tool_calls:
    tool_call = ai_msg.tool_calls[0]

    tool_result = get_text_length.invoke(tool_call)

    messages.append(
        ToolMessage(
            content=str(tool_result),
            tool_call_id=tool_call["id"]
        )
    )

final = llm_with_tools.invoke(messages)

print(final.content)

