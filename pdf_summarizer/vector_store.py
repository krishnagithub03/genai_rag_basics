from langchain_chroma import Chroma


def store_in_vectordb(chunks, embeddings):
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    return vector_store

def retrieve_docs(vector_store, query):
    docs = vector_store.similarity_search(query, k=3)

    return docs