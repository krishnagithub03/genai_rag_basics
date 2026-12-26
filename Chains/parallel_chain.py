from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableParallel

load_dotenv()

# what to build - a chain that takes in a document, generates notes and quiz and returns both to user
# document -> generate notes and generate quiz -> return both to user 

model = ChatGoogleGenerativeAI(
    model = 'gemini-2.5-flash-lite',
    temperature = 1.0
)
template1 = PromptTemplate(
    template = "Write short notes from the following text \n {text}",
    input_variables=['text']
)

template2 = PromptTemplate(
    template = "generate a quiz of 5 question and answers from the following text \n {text}",
    input_variables=['text']
)

template3 = PromptTemplate(
    template = "Merge the provided notes and quiz into a single document \n notes : {notes} and quiz : {quiz} ",
    input_variables=['notes', 'quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes' : template1 | model | parser,
    'quiz' : template2 | model | parser
})

merge_chain = template3 | model | parser

final_chain = parallel_chain | merge_chain
text = """
Artificial Intelligence (AI) is the field of computer science that enables machines to perform tasks requiring human intelligence.
It uses techniques like machine learning, natural language processing, and computer vision.
AI can analyze large amounts of data and make predictions or decisions quickly.
Common applications of AI include chatbots, recommendation systems, and self-driving cars.
As AI continues to evolve, it is transforming industries such as healthcare, education, and finance.
"""
res = final_chain.invoke({'text' :  text})
print(res)
print(final_chain.get_graph().print_ascii())