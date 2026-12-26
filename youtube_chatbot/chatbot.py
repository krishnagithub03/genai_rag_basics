from youtube_transcript_api import YouTubeTranscriptApi
import re 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()


url = "https://www.youtube.com/watch?v=GhV8_3Fedzs"

match = re.search(r"[?&]v=([^&]+)", url)

if match:
    id = match.group(1)
else: 
    raise Exception('invalid URL')

ytt_api = YouTubeTranscriptApi()
fetched_transcript = ytt_api.fetch(video_id = id)

# format documents 
formatted_docs = ' '.join([snippet.text for snippet in fetched_transcript])

# now let's split the documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 200,
    chunk_overlap = 20
)
chunks_list = text_splitter.split_text(formatted_docs)

chunks = [Document(page_content=chunk) for chunk in chunks_list]

# create embeddings and store in vector db 

embedding_model = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    task="feature-extraction"
)
vector_store = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)

# let's retrieve when query is there 
query = "Summarize this video in short?"

retriever = vector_store.as_retriever(
    search_kwargs={"k": 2},
    search_type="similarity"
)
# compressor
llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    temperature = 0.5
)
compressor = LLMChainExtractor.from_llm(
    llm = llm
)
compression_retriever = ContextualCompressionRetriever(
    base_retriever=retriever,
    base_compressor=compressor
)

template = PromptTemplate(
    input_variables=["context", "question"],
    template="You are a helpful assistant. If the context does not contain the answer, respond with 'I don't know'. Answer the question based on the following context: {context} \n Question: {question}"
)

# compressed_docs = compression_retriever.invoke(query)

def format_docs(compressed_docs):
    context = "\n".join([doc.page_content for doc in compressed_docs])
    return context

# prompt = template.invoke({"context": context, "question": query})

# res = llm.invoke(prompt)
# print(res.content)

# building chain
#  query -> retriever -> compressor -> llm -> response -> prompt -> llm -> final response

# now there are 2 chains 
# question -> prompt -> llm -> final response (this is simple as question is given)
# context -> prompt -> llm -> final response (this requires context )

# for context : question - > retriever -> compressor -> context 

# paralel chain for question and context

parallel_chain = RunnableParallel({
    'question' : RunnablePassthrough(),
    'context' : retriever | RunnableLambda(format_docs)
})

print(parallel_chain.invoke(query))

parser = StrOutputParser()

second_chain  = template | llm | parser 

merged_chain = parallel_chain | second_chain

res  = merged_chain.invoke(query)
print(res)