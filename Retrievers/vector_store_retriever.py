from langchain_chroma import Chroma 
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()
model = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    task="feature-extraction",
)


documents = [
    Document(
        page_content="Virat Kohli is an Indian cricketer and former captain of the Indian national team. He is widely regarded as one of the greatest batsmen in the history of cricket.",
        metadata={"team": "RCB"}),
    Document(
        page_content="Sachin Tendulkar is a former Indian cricketer and one of the greatest batsmen in the history of cricket. He is often referred to as the 'God of Cricket' and has a massive fan following worldwide.",
        metadata={"team": "MI"}),
        Document(
        page_content="MS Dhoni is a former Indian cricketer and one of the most successful captains in the history of cricket. He is known for his calm demeanor and exceptional leadership skills.",
        metadata={"team": "CSK"})
]

#create vector store and add documents to it

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=model,
    persist_directory="./chroma_db",
    collection_name="sample_collection"
)

# this is used for advnace search strategy where we can use retriever to search the document based on query and get the relevant document from the vector store.

retreiver = vector_store.as_retriever(
    search_kwargs={"k": 2}
)

query = "Who is the best batsman in RCB team?"
similar_docs = retreiver.invoke(query)
print(similar_docs)