from langchain_community.document_loaders import PyPDFLoader
import tempfile
import os


def load_documents(uploaded_files):
    """
    Load one or more uploaded PDF files
    and return LangChain Document objects.
    """

    documents = []

    for uploaded_file in uploaded_files:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())

            temp_path = temp_file.name

        loader = PyPDFLoader(temp_path)

        docs = loader.load()

        documents.extend(docs)

        os.remove(temp_path)

    return documents