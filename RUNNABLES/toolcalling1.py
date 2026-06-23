from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool 
from langchain_core.messages import HumanMessage,ToolMessage
from rich import print 

@tool
def get_text_length(text:str) -> int:
    """Return the number of charecter in a given text"""
    return len(text)

tools = {
    "get_text_length" : get_text_length
}

llm = ChatMistralAI(model = "mistral-small-2506")

#tool binding
llm_with_tool = llm.bind_tools([get_text_length])

message = []
prompt = input("You:")
query = HumanMessage(prompt)
message.append(query)
print(message)

result = llm_with_tool.invoke(message)

message.append(result)
print(message)

if result.tool_calls:
    tool_call = result.tool_calls[0]

    tool_name = tool_call["name"]

    tool_result = tools[tool_name].invoke(
        result.tool_calls[0]["args"]
)

    message.append(
        ToolMessage(
            content=str(tool_result),
            tool_call_id=tool_call[0]["id"]
        )
    )
    print(message)
reult=llm_with_tool.invoke(message)
print(result.content)