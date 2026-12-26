from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal, Optional
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    temperature=0.3
)
#schema TypeDict 
# class Review(TypedDict):
#     rating: Annotated[Literal[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "Rate the review out of 10"]
#     summary: Annotated[str, "A short summary of the review in one line"]
#     sentiment: Annotated[Literal["positive", "negative", "neutral"], "Sentiment of the review"]
#     pros: Annotated[Optional[list[str]], "Write down all the pros in a list"]
#     cons: Annotated[Optional[list[str]], "Write down all the cons in a list"]
#     author : Annotated[str, "Return the name of the author of review"]

class Review(BaseModel):
    summary : str = Field(description="A short summary of the review in one line")
    sentiment : Literal['pos', 'neg', 'mix'] = Field(description="Sentiment of the review")
    pros: Optional[list[str]] = Field(default=None, description="Write down all the pros in a list")
    cons: Optional[list[str]] = Field(default=None, description="Write down all the cons in a list")

structured_model = model.with_structured_output(Review)

res = structured_model.invoke("""The Samsung Galaxy S25 Ultra has an exceptional camera system with stunning low-light performance and a 200MP sensor that captures incredible detail. However, the battery life is just average for a flagship, and the S Pen feels more like a gimmick than a productivity tool at this price point.
Review By Krishna Agrawal                              
""")

print(res)
