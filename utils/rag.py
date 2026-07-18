from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


def create_rag_chain(api_key):

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are an AI assistant.

Answer ONLY from the provided context.

If the answer is not present in the context,
say:

"I couldn't find this information in the uploaded documents."

Context:
{context}

Question:
{question}
"""
    )

    return llm, prompt