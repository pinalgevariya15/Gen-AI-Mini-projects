from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
llm = HuggingFacePipeline.from_model_id(
    model_id ="TInyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        max_new_tokens=200,
        do_sample=False,
        repetition_penalty=1.03,                      
    ),
)
chat_model = ChatHuggingFace(llm=llm)
result =chat_model.invoke("what is data science?")
print(result.content)