from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

text = """
"""

splitter = SemanticChunker(
    embeddings=GoogleGenerativeAIEmbeddings(),
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)
docs = splitter.create_documents([text])
print(docs)