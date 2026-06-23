from langchain_huggingface import HuggingFaceEmbeddings

embedding= HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    )
text= [
    "Hello this is venom",
    "Good Morning!",
    "You ala are very beautiful",
]

vector= embedding.embed_documents(text)
print(vector)
