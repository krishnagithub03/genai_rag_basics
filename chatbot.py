from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage 
load_dotenv()

model = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    temperature=0.3
)

chat_history = [
    SystemMessage(content="you are a helpful ai assitant")
]

while True:
    query = input("You: ")
    chat_history.append(HumanMessage(content=query))
    if query.lower() in ['exit', 'quit']:
        print("Exiting the chat. Goodbye!")
        break
    res = model.invoke(chat_history)
    chat_history.append(AIMessage(content=res.content))
    print("Bot:", res.content)

print("\nChat History:", chat_history)