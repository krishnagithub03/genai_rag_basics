from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector = embedding.embed_query("Paris is the capital of France") # this is for singel query
docs = ["Paris is the capital of France", "Berlin is the capital of Germany"]
vector2 = embedding.embed_documents(docs) # this is for list of query

print(str(vector))
print(str(vector2))