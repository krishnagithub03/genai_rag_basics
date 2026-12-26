from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=32)
res = embedding.embed_query("Paris is the capital of France") # this is for singel query 
docs = ["Paris is the capital of France", "Berlin is the capital of Germany"]
res2 = embedding.embed_documents(docs) # this is for list of query

print(str(res))
print(str(res2))