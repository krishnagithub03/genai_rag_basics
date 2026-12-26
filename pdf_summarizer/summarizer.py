from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()


def answer_question(context, question):
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
    )

    prompt_template = ChatPromptTemplate.from_messages([
        (
            "human",
            "You are a PDF question-answering assistant.\n"
            "For questions about the uploaded PDF, answer the user's question "
            "using only the provided context. Do not summarize unless the user "
            "asks for a summary. If the context does not contain the answer, "
            "say you could not find it in the PDF. For greetings or small talk, "
            "respond briefly and naturally. For questions unrelated to the PDF, "
            "explain that you can only answer questions about the uploaded PDF.\n\n"
            "Context:\n{context}\n\n"
            "User question: {question}"
        ),
    ])

    chain = prompt_template | model
    res = chain.invoke({"context": context, "question": question})

    return res.content[0]['text']