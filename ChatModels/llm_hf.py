from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
)

model = ChatHuggingFace(
    llm=llm,
    temperature=0.0,
    max_completion_tokens=100
)
res = model.invoke("What is the capital of France?")

print(res.content)
