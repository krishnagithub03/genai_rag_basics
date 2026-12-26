from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

documents = [
    "Virat Kohli is a former Indian captain known for his aggressive batting, run-chasing prowess, and consistency across all formats.",
    "AB de Villiers, nicknamed Mr. 360, was a South African batter famous for his innovative shots and ability to score all around the wicket.",
    "Bhuvneshwar Kumar is an Indian right-arm swing bowler renowned for his ability to move the new ball both ways at a deceptive pace.",
    "MS Dhoni, the calm and composed wicketkeeper-batter, captained India to ICC titles including the 2007 T20 World Cup, 2011 ODI World Cup, and 2013 Champions Trophy.",
    "Sachin Tendulkar, often called the 'God of Cricket', is the only batter with 100 international centuries and over 34,000 international runs.",
]

# query = "Who is known for finishing matches under pressure as a captain?"
query = "Tell me about Bhuvi"
embedding = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    task="feature-extraction",
)
doc_vector = embedding.embed_documents(documents)

query_vector = embedding.embed_query(query)

similarity_scores = cosine_similarity([query_vector], doc_vector)[0]

most_similar_doc_index = np.argmax(similarity_scores)
most_similar_doc = documents[most_similar_doc_index]

print("Query:")
print(query)
print("Most similar document:")
print(most_similar_doc)
print("Similarity score:", similarity_scores[most_similar_doc_index])
