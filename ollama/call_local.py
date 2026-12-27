from ollama import chat

response = chat(
    model="qwen2.5:0.5b",
    messages=[
        {"role": "system", "content": "You are a concise coding assistant."},
        {"role": "user", "content": "give code for bfs in python"},
    ],
    stream=True,
)

for chunk in response:
    print(chunk["message"]["content"], end="", flush=True)