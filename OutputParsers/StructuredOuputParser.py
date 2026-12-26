from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
# old legacy code, wont work now 
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

load_dotenv()

model = ChatGoogleGenerativeAI(
    model = 'gemini-2.5-flash',
    temperature = 1.0
)

schema = [
    ResponseSchema(name='fact1', description='A fact about the topic'),
    ResponseSchema(name='fact2', description='Another fact about the topic'),
    ResponseSchema(name='fact3', description='One more fact about the topic')
]
parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template = "Write 3 facts about {topic} \n {format_instructions}",
    input_variables=['topic'],
    partial_variables={'format_instructions' : parser.get_format_instructions()}
)

chain = template | model | parser 
res = chain.invoke({'topic' : 'AI'})

print(res)