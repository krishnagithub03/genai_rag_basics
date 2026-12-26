from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    temperature=1
)

Prompt = PromptTemplate(
    template="Summarize the following content: \n {content}",
    input_variables=['content']
)
parser = StrOutputParser()

loader = PyPDFLoader(
    file_path="C:\\Users\\krishna.agrawal\\pdf_summarizer\\pdf_summarizer\\sample.pdf"
)
docs = loader.load()
print(len(docs)) # will be equal to no of pages 


