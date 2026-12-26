from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

load_dotenv()

model = ChatGoogleGenerativeAI(
    model = 'gemini-2.5-flash-lite',
    temperature = 1.0
)

parser = JsonOutputParser()

template = PromptTemplate(
    template = 'Write a name, age, city of fictional character \n {format_instructions}',
    input_variables=[],
    partial_variables={'format_instructions' : parser.get_format_instructions()}
)

chain = template | model | parser
res = chain.invoke({})
print(res)