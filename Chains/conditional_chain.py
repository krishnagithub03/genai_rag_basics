# app 
# user feeback mechanism 
# feedback - > sentiment, 
# if pos-> thank you , neg-> sorry for inconvinience


# feedback -> sentiment extract -> pos -> model -> pos_reply 
                    #            -> neg -> model -> neg_reply 
                    # 
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableBranch, RunnableParallel, RunnableLambda
from typing import Literal

load_dotenv()

model = ChatGoogleGenerativeAI(
    model = 'gemini-2.5-flash-lite',
    temperature = 1.0
)

review = """
This is a wonderful smartphone, the cameras are great and the rest of the features are good.
"""

class sentiment(BaseModel):
    review: str = Field(description="Review of the product from user")
    sentiment: Literal['positive', 'negative'] = Field(description="Sentiment of the review")

parser = PydanticOutputParser(pydantic_object=sentiment)
str_parser = StrOutputParser()

template1 = PromptTemplate(
    template = "Classify the sentiment of the following review into positive or negative \n {review} \n {format_instructions}",
    input_variables=['review'],
    partial_variables={'format_instructions' : parser.get_format_instructions()}
)

template2 = PromptTemplate(
    template = "Based on the follwing positive review {review} \n Generate a response from the owner to the consumer in formal tone",
    input_variables=['review']
)
template3= PromptTemplate(
    template = "Based on the follwing negative review {review} \n Generate a response from the owner to the consumer in formal tone",
    input_variables=['review']
)


classifier_chain = template1 | model | parser 


# branch_chain = RunnableBranch(
#     (condition, chain to execute when it is true),
#     (condition, chain to execute when it is true),
# default chain
# )
pos_chain = template2 | model | str_parser
neg_chain = template3 | model | str_parser

branch_chain = RunnableBranch(
    (lambda x:x.sentiment=='positive', pos_chain),
    (lambda x:x.sentiment=='negative', neg_chain),
    RunnableLambda(lambda x: " Could not find Setiment")
)

merged_final_chain = classifier_chain | branch_chain
res = merged_final_chain.invoke({'review' : review})
print(res)
print(merged_final_chain.get_graph().print_ascii())
