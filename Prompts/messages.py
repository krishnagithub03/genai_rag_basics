from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

messages = [
    SystemMessage(content="You are a helpful assistant that translates English to French. Translate the user sentence."),
    HumanMessage(content="I love programming."),
]

model = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    temperature=0.3
)

res = model.invoke(messages)

messages.append(AIMessage(content=res.content))
print(messages)

