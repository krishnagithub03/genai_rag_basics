from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
from langchain_core.load import loads

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
)
model = ChatHuggingFace(
    llm=llm,    
    temperature=0.0,
    max_completion_tokens=100
)
st.title("Reasearch Assistant")

paper_input = st.selectbox("Select a research paper:", ["Attention is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "GPT-3: Language Models are Few-Shot Learners"])
style_input = st.selectbox("Select a response style:", ["Beginner-friendly", "Technical", "Code-oriented", "Mathematical", "Analogy-based"])
length_input = st.selectbox("Select a response length:", ["Short (1-2 sentences)", "Medium (1-2 paragraphs)", "Long (detailed explanation)"])

# template = PromptTemplate(
#     template="""You are a helpful assistant that explains research papers in a {style} style and provides {length} responses. Explain the key concepts and contributions of the paper "{paper}" in a way that is easy to understand for someone new to the topic.
#     """,
#     input_variables=["style", "length", "paper"],
#     validate_template=True
# )

with open("C:\\Users\\krishna.agrawal\\pdf_summarizer\\paper_summary_template.json", "r") as f:
    template = loads(f.read())
#fill the placeholders in the template with the user inputs
# prompt = template.invoke({
#     "paper" : paper_input, "style": style_input, "length": length_input})

if st.button("Summarize Paper"):
    chain = template | model  
    res = chain.invoke(
        {
    "paper" : paper_input, "style": style_input, "length": length_input}
    )
    st.write(res.content)

