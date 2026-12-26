from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()

embeddings = HuggingFaceEndpointEmbeddings(
    model = "sentence-transformers/all-MiniLM-L6-v2",
    task = "feature-extraction"
)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

documents = [
    # write 5 docs with 3 simialr docs and 2 dissimilar docs 
    # replace each doc with heath , food, exercise, stress 
    Document(
        page_content="Heath is the state of being free from illness or injury. It is a state of complete physical, mental and social well-being.",
    ),
    Document(
        page_content="Food is any substance consumed to provide nutritional support for an organism. It is usually of plant or animal origin, and contains essential nutrients that the body needs to function properly.",
    ),
    Document(
        page_content="Exercise is any bodily activity that enhances or maintains physical fitness and overall health. It is performed for various reasons, including strengthening muscles and the cardiovascular system, honing athletic skills, weight loss or maintenance, and for enjoyment.",
    ),
    Document(
        page_content="Stress is a feeling of emotional or physical tension. It can come from any event or thought that makes you feel frustrated, angry, or nervous.",
    ),
]

vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embeddings
)


# simple retriever
similar_retriever = vector_store.as_retriever(
    search_kwargs={"k": 2},
    search_type="similarity"
    )
multi_query_retriever = MultiQueryRetriever.from_llm(
    llm=llm,
    retriever=vector_store.as_retriever(search_kwargs={"k": 2})
)

#   write ambigious query here to test the multi query retriever
query = "What is langchain?"
similar_docs = similar_retriever.invoke(query)
multi_query_docs = multi_query_retriever.invoke(query)
print("Similar Retriever Results:")
print(similar_docs)
print("Multi Query Retriever Results:")
print(multi_query_docs)
