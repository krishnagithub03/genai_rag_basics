from langchain_community.document_loaders import TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    temperature=1.0
)
prompt = PromptTemplate(
    template='Write a very short summary for provided text: \n {text}',
    input_variables=['text']
)

parser = StrOutputParser()

loader = TextLoader('C:\\Users\\krishna.agrawal\\pdf_summarizer\\fifa.txt', encoding='utf-8')
docs = loader.load()
# print(docs) # return list of document objects with page content and metadata
# print(docs[0].page_content) # return the text content of the first document

chain = prompt | model | parser

res = chain.invoke({'text' : docs[0].page_content})
print("Summary:\n", res)