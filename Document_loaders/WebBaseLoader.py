from langchain_community.document_loaders import WebBaseLoader

url = "https://www.google.com"
loader = WebBaseLoader(
    web_path=url
)
docs = loader.load()
print(docs)