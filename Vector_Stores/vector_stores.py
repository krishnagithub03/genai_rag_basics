from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

model = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001')

doc1 = Document(
    page_content="Virat Kohli is an Indian cricketer and former captain of the Indian national team. He is widely regarded as one of the greatest batsmen in the history of cricket." \
    "Kohli has received numerous awards and accolades for his performances on the field, including the Sir Garfield Sobers Trophy for ICC Cricketer of the Year in 2017 and 2018. He has also been named the Wisden Leading Cricketer in the World multiple times." \
    "Kohli is known for his aggressive batting style and his ability to chase down targets. He has scored over 70 international centuries across all formats of the game and holds several records, including being the fastest to reach 8,000, 9,000, and 10,000 runs in One Day Internationals (ODIs).",
    metadata={"team" : "RCB"}
)
doc2 = Document(
    page_content="Sachin Tendulkar is a former Indian cricketer and one of the greatest batsmen in the history of cricket. He is often referred to as the 'God of Cricket' and has a massive fan following worldwide." \
    "Tendulkar holds numerous records in international cricket, including being the highest run-scorer in both Test and One Day International (ODI) formats. He was the first player to score a double century in ODIs and has scored 100 international centuries across all formats.",
    metadata={"team" : "MI"}
)

docs = [doc1, doc2]

vector_store = Chroma(
    embedding_function=model,
    persist_directory="./chroma_db",
    collection_name="cricket_players"
)
Chroma.from_documents(
    documents=docs,
    embedding=model,
    persist_directory="./chroma_db",
    collection_name="cricket_players"
)

# adding docs 
vector_store.add_documents(docs)

# get doc 
vector_store.get() # return all docs in the collection
vector_store.get(include=['embeddings', 'documents', 'metadatas']) 

# search docs 
similar_doc = vector_store.similarity_search(
    query="Who is the best batsman in RCB team?", 
    k=2
)
print(similar_doc)

similarity_score = vector_store.similarity_search_with_score(
    query="Who is the best batsman in MI team?", 
    k=2
)
print(similarity_score)

# update doc 
vector_store.update(
    ids=[similar_doc[0].metadata['id']], 
    documents=[Document(
        page_content=similar_doc[0].page_content + " He is also the captain of RCB team.", 
        metadata=similar_doc[0].metadata
    )]
)

# delete doc
vector_store.delete(ids=[similar_doc[0].metadata['id']])
