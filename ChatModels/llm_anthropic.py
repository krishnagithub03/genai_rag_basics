from langchain_anthopic import ChatAnthropic
from dotenv import load_dotenv

model = ChatAnthropic(
    model = "claude-3-5-sonnet-20240909"
)
res = model.invoke("What is the capital of France?")
print(res.content)