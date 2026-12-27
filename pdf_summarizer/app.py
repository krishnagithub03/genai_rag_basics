# from pdf_loader import load_pdf
# from chunking import split_text
# from embeddings import get_embeddings
# from vector_store import store_in_vectordb, retrieve_docs
# from summarizer import answer_question

# #load pdf 
# pdf = load_pdf("/Users/krishnaagrawal/vscode/AI_backend_devops/GenAI_Langchain_RAG/pdf_summarizer/sample.pdf")

# #chunking
# chunks = split_text(pdf)


# #doc -> parse -> chunks -> embeddings -> vector store -> query -> relevant chunks -> answer

# #embeddings
# embeddings = get_embeddings()

# #store in vector db
# vector_store = store_in_vectordb(chunks, embeddings)

# print("PDF loaded. You can now ask questions. Type 'exit' or 'quit' to stop.\n")

# while True:
#     query = input("You: ")
#     if query.lower() in ["exit", "quit"]:
#         print("Exiting. Goodbye!")
#         break
#     # retrieve relevant documents based on the query
#     docs = retrieve_docs(vector_store, query)
#     context = "\n".join([doc.page_content for doc in docs])
#     # answer the question using the retrieved documents
#     answer = answer_question(context, query)
#     print("Bot:", answer, "\n")



import hashlib
import os
import tempfile

from query_rewrite import query_rewrite
import streamlit as st

from pdf_loader import load_pdf
from chunking import split_text
from embeddings import get_embeddings
from vector_store import store_in_vectordb, retrieve_docs
from summarizer import answer_question

st.title("PDF Q&A Chatbot")

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    # Process PDF only once per upload, keyed by its actual contents.
    pdf_bytes = uploaded_file.getvalue()
    file_key = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state.get("file_key") != file_key:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name

        with st.spinner("Processing PDF..."):
            pdf = load_pdf(tmp_path)
            chunks = split_text(pdf)
            embeddings = get_embeddings()
            vector_store = store_in_vectordb(chunks, embeddings)

        os.unlink(tmp_path)
        
        st.session_state.file_key = file_key
        st.session_state.vector_store = vector_store
        st.session_state.chat_history = []
        st.success("PDF loaded! Ask your questions below.")

# ── Chat UI ───────────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display existing conversation
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Accept new user input
if "vector_store" in st.session_state:
    query = st.chat_input("Ask a question about the PDF...")
    if query:
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.write(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                refined_query = query_rewrite(query)
                print(f"Refined query: {refined_query}")
                docs = retrieve_docs(st.session_state.vector_store, refined_query)
                context = "\n".join([doc.page_content for doc in docs])
                answer = answer_question(context, refined_query)
            st.write(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
else:
    st.info("Please upload a PDF to start chatting.")