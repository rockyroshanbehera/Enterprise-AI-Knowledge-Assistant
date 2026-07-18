import os
import streamlit as st
from dotenv import load_dotenv

from langchain_chroma import Chroma

from utils.pdf_loader import load_documents
from utils.splitter import split_documents
from utils.embeddings import load_embedding_model
from utils.rag import create_rag_chain

# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------

load_dotenv()

GOOGLE_API_KEY = os.getenv("AQ.Ab8RN6IOl8y3tL1piYgPeFwQ9fWK3TV9iw0MzXdpHvbNgMc2zA")

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Enterprise AI Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------------------------
# Session State
# --------------------------------------------------

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None

if "llm" not in st.session_state:
    st.session_state.llm = None

if "prompt" not in st.session_state:
    st.session_state.prompt = None

# --------------------------------------------------
# Title
# --------------------------------------------------

st.title("🤖 Enterprise AI Knowledge Assistant")

st.markdown("""
Ask questions from your enterprise documents using
**Google Gemini + LangChain + ChromaDB**
""")

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF Files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.success(f"✅ {len(uploaded_files)} PDF(s) Uploaded")

        if st.button("🚀 Process Documents"):

            with st.spinner("Processing Documents..."):

                # Load PDFs
                documents = load_documents(uploaded_files)

                # Split into Chunks
                chunks = split_documents(documents)

                # Load Embedding Model
                embedding_model = load_embedding_model()

                # Create Vector Database
                vector_db = Chroma.from_documents(
                    documents=chunks,
                    embedding=embedding_model,
                    persist_directory="chroma_db"
                )

                # Create Retriever
                retriever = vector_db.as_retriever(
                    search_kwargs={"k": 3}
                )

                # Load Gemini
                llm, prompt = create_rag_chain(GOOGLE_API_KEY)

                # Store in Session State
                st.session_state.vector_db = vector_db
                st.session_state.retriever = retriever
                st.session_state.embedding_model = embedding_model
                st.session_state.llm = llm
                st.session_state.prompt = prompt

            st.success("✅ Knowledge Base Ready!")

    st.divider()

    st.header("⚙️ Settings")

# --------------------------------------------------
# Main Chat Area
# --------------------------------------------------

st.subheader("💬 Ask Questions")

question = st.text_input("Enter your question")

if st.button("Ask"):

    if st.session_state.retriever is None:

        st.warning("⚠️ Please process your documents first.")

    elif question == "":

        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching Documents..."):

            # Retrieve Relevant Chunks
            retrieved_docs = st.session_state.retriever.invoke(question)

            # Create Context
            context = "\n\n".join(
                [doc.page_content for doc in retrieved_docs]
            )

            # Create Prompt
            final_prompt = st.session_state.prompt.format_messages(
                context=context,
                question=question
            )

            # Gemini Response
            response = st.session_state.llm.invoke(final_prompt)

        st.subheader("📌 Answer")

        st.write(response.content)

        st.divider()

        st.subheader("📄 Sources")

        for doc in retrieved_docs:

            st.write(
                f"📄 {doc.metadata['source']} | Page {doc.metadata['page']+1}"
            )