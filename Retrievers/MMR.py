from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()
embedding = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    task="feature-extraction",
)

documents = [
    Document(
        page_content="langchain is a framework for building applications with LLMs. It provides a simple interface for working with LLMs and allows you to easily integrate them into your applications.",
    ),
    Document(
        page_content="FAISS is a library for efficient similarity search and clustering of dense vectors. It is developed by Facebook AI Research and is widely used in the field of machine learning and natural language processing."
    ),
    Document(
        page_content="langchain provides a simple interface for working with LLMs and allows you to easily integrate them into your applications. It also provides a number of tools for working with LLMs, such as a retriever and a vector store."
    )
]

vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embedding
)

retiever = vector_store.as_retriever(
    search_kwargs={"k": 2, "lambda_mult": 0.5, "search_type": "mmr"}
)

query = "What is langchain?"
similar_docs = retiever.invoke(query)
print(similar_docs)