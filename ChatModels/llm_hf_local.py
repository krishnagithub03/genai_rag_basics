from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 100, "temperature": 0.0}
)

model = ChatHuggingFace(llm=llm)

res = model.invoke("What is the capital of France?")

print(res.content)
