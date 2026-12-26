from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text = """
def sum(a:int, b:int):
    return a+b
"""
splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size = 100,
    chunk_overlap = 0
)

res = splitter.split_text(text)

print(res)