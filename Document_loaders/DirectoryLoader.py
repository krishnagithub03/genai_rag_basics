from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path="C:\\Users\\krishna.agrawal\\pdf_summarizer\\books",
    glob='*.pdf',
    loader_cls=PyPDFLoader
)
# docs = loader.load()
docs = loader.lazy_load()

for doc in docs:
    print(doc.metadata)
