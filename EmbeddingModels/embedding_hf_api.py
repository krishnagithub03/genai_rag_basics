from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv

load_dotenv() 

embedding = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    task="feature-extraction",
)

vector = embedding.embed_query("Paris is the capital of France")  # single query

docs = ["Paris is the capital of France", "Berlin is the capital of Germany"]
vector2 = embedding.embed_documents(docs)  # list of queries

print(str(vector))
print(str(vector2))
