from langchain_community.document_loaders import PyPDFLoader

def load_pdf(file_path : str):
    try: 
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        return documents
    except FileNotFoundError:
        print(f"FIle not found at path {file_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

# if __name__ == "__main__":
#     pdf_path = "C:\\Users\\krishna.agrawal\\pdf_summarizer\\pdf_summarizer\\sample.pdf"
#     load_pdf(pdf_path)