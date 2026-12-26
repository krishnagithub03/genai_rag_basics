from langchain_core.prompts import ChatPromptTemplate


template = ChatPromptTemplate([
    ('system', 'You are a helpful AI assistant for {domain} and you provide {response_style} responses.'),
    ('human', 'What is the capital of France?'),
])
prompt = template.invoke({'domain' : 'geography', 'response_style' : 'concise'})

print(prompt)