from ollama import chat
import json 

def query_rewrite(query: str) -> str:
    """
    Rewrite the user's query to be more specific and relevant for the PDF context.
    
    Args:
        query (str): The original user query.

    Returns:
        str: The rewritten query.
    """
    ollama_local_call = chat(
    model="qwen2.5:0.5b",
    messages=[
        {"role": "system", "content": """You are a search engine and you want to extract the relevant keyword, codewords or proper names from a query. 
Please, extract them and list them in a comma-separated list. Reply with the list of keywords only."""},
        {"role": "user", "content": "" + query},
    ],
    )
    keywords = str(ollama_local_call["message"]["content"].strip())
    json_output = json.dumps({
        "original_query": query,
        "keywords": keywords
    })
    print(f"Query rewrite result: {json_output}")
    return str(json_output)