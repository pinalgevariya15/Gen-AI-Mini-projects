from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

#prompt Template
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple words"
)

#model
model = ChatMistralAI(model = "mistral-small-2506")

#output parser
parser = StrOutputParser()

chain = prompt | model | parser
result =chain.invoke("Machine Learning")
print(result)

"""
#step-by-step manual flow
#Format the prompt
formatted_prompt = prompt.format_messages(topic="Machine Learning")

#call the model manually
response = model.invoke(formatted_prompt)

#parse the output manually
final_output = parser.parse(response.content)

print(final_output)
"""
