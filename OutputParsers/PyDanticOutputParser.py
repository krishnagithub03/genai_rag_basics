from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
# old legacy code, wont work now 
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model = 'gemini-2.5-flash',
    temperature = 1.0
)

class Facts(BaseModel):
    fact1: str = Field(description='A fact about the topic')
    fact2: str = Field(description='Another fact about the topic')
    fact3: str = Field(description='One more fact about the topic')

parser = PydanticOutputParser(pydantic_object=Facts)

template = PromptTemplate(
    template = "Write 3 facts about {topic} \n {format_instructions}",
    input_variables=['topic'],
    partial_variables={'format_instructions' : parser.get_format_instructions()}
)

chain = template | model | parser 
res = chain.invoke({'topic' : 'AI'})

print(res)