from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

embedding_model = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    task="feature-extraction",
)

llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    temperature = 0.5
)

docs = [
    # write 5 different docs not related to each other 
    Document(page_content="Heath is the state of being free from illness or injury. It is a state of complete physical, mental and social well-being."),
    Document(page_content="Food is any substance consumed to provide nutritional support for an organism. It is usually of plant or animal origin, and contains essential nutrients that the body needs to function properly."),
    Document(page_content="Exercise is any bodily activity that enhances or maintains physical fitness and overall health. It is performed for various reasons, including strengthening muscles and the cardiovascular system, honing athletic skills, weight loss or maintenance, and for enjoyment."),
    Document(page_content="Stress is a feeling of emotional or physical tension. It can come from any event or thought that makes you feel frustrated, angry, or nervous."),
    Document(page_content="Langchain is a framework for building applications with LLMs. It provides a simple interface for working with LLMs and allows you to easily integrate them into your applications.")
]

vector_store = FAISS.from_documents(
    documents=docs,
    embedding=embedding_model
)

# normal retrieval 
retrieval = vector_store.as_retriever(
    search_type="similarity", 
    search_kwargs={'k' : 2}
)

# compressor 
compressor = LLMChainExtractor.from_llm(
    llm = llm
)
# contexual compression retriever
compression_retriever = ContextualCompressionRetriever(
    base_retriever=retrieval,
    base_compressor=compressor 
)

query = "explain the concept of health and food?"
compressor_docs = compression_retriever.invoke(query)
print(compressor_docs)