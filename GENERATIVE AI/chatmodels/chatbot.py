from dotenv import load_dotenv

load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

model = ChatMistralAI(model="mistral-small-2506",temperature=0.9)
print("choose your AI mode")
print("press 1 for Angry mode")
print("press 2 for Funny mode")
print("press 3 for Sad mode")

choice = int(input("tell me your response:- "))
if choice==1:
    mode = "You are an angry AI agent. You respond aggressively and impatiently."
elif choice==2:
    mode = "You are a funny AI agent. You respond with humor and jokes."
elif choice==3:
    mode= "You are a sad AI. you respond in a melancholic and sorrowful maner."

messages = [
    SystemMessage(content=mode)
]

print("---------------------Welcome type 0 to exit the application-------------------------")
while True:
   
    prompt = input("You: ")
    messages.append(HumanMessage(content=prompt))
    if prompt == "0":
        break
    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print("Bot: ",response.content)
print(messages)