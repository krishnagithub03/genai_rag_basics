import os
from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

load_dotenv()

es = Elasticsearch(
    "http://localhost:9200",
    api_key=os.getenv("ELASTICSEARCH_API_KEY"),
)

print(es.info()["version"]["number"])
