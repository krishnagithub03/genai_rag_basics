from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="C:\\Users\\krishna.agrawal\\pdf_summarizer\\sample.csv")

docs = loader.load()
print(len(docs))
print(docs[1])