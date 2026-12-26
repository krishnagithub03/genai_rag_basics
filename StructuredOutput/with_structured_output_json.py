from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal, Optional
from pydantic import BaseModel, Field
import json 

load_dotenv()

model = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    temperature=0.3
)

json_schema = {
    "title" : "Review",
    "type" : "object",
    "properties" : {
        "summary" : {
            "type" : "string",
            "description" : "A short summary of the review in one line"
        },
        "sentiment" : {
            "type" : "string",
            "enum" : ["pos", "neg", "mix"],
            "description" : "Sentiment of the review"
        },
        "pros" : {
            "type" : "array",
            "items" : {
                "type" : "string"
            },
            "description" : "Write down all the pros in a list"
        },
        "cons" : {
            "type" : "array",
            "items" : {
                "type" : "string"
            },
            "description" : "Write down all the cons in a list"
        },
    },
    "required" : ["summary", "sentiment"]
}

structured_model = model.with_structured_output(method="json_mode", schema=json_schema)

res = structured_model.invoke("""The Samsung Galaxy S25 Ultra has an exceptional camera system with stunning low-light performance and a 200MP sensor that captures incredible detail. However, the battery life is just average for a flagship, and the S Pen feels more like a gimmick than a productivity tool at this price point.
Review By Krishna Agrawal                              
""")

print(res)
