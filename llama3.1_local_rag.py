from uuid import uuid4

import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama

st.title("Chat with Webpage 🌐")
st.caption("Chat with a webpage using local Llama 3.2 and RAG")

# Get the webpage URL from the user
webpage_url = st.text_input("Enter Webpage URL", type="default")

# Connect to Ollama
ollama_endpoint = "http://127.0.0.1:11434"
ollama_model = "llama3.2"
ollama = ChatOllama(model=ollama_model, base_url=ollama_endpoint)

if webpage_url:
    # Streamlit reruns the script for each question. Rebuild only when the page changes.
    indexed_url, vectorstore = st.session_state.get("indexed_page", (None, None))
    if indexed_url != webpage_url:
        # 1. Load the data
        loader = WebBaseLoader(webpage_url)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=10)
        splits = text_splitter.split_documents(docs)

        # 2. Index this page in its own collection so retrieval uses only its chunks.
        embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=ollama_endpoint)
        new_index = Chroma(
            collection_name=f"webpage-{uuid4().hex}",
            embedding_function=embeddings,
        )
        try:
            new_index.add_documents(splits)
        except Exception:
            new_index.delete_collection()
            raise
        st.session_state.indexed_page = (webpage_url, new_index)
        if vectorstore is not None:
            vectorstore.delete_collection()
        vectorstore = new_index

    # 3. Ask the LLM to answer from the retrieved context only
    def ollama_llm(question, context):
        """Answer the question using only the retrieved context."""
        formatted_prompt = (
            "Answer the question using ONLY the context below. "
            "If the context does not contain the answer, reply exactly: "
            "\"I couldn't find that in this page.\"\n\n"
            f"Question: {question}\n\nContext: {context}"
        )
        response = ollama.invoke([("human", formatted_prompt)])
        return response.content.strip()

    # 4. RAG setup
    retriever = vectorstore.as_retriever()

    def combine_docs(docs):
        """Join the text of the retrieved chunks into one string."""
        return "\n\n".join(doc.page_content for doc in docs)

    def rag_chain(question):
        """Retrieve the closest chunks, then ask the LLM to answer from them."""
        retrieved_docs = retriever.invoke(question)
        formatted_context = combine_docs(retrieved_docs)
        return ollama_llm(question, formatted_context), retrieved_docs

    st.success(f"Loaded {webpage_url} successfully!")

    # Ask a question about the webpage
    prompt = st.text_input("Ask any question about the webpage")

    # Chat with the webpage
    if prompt:
        result, sources = rag_chain(prompt)
        st.write(result)
        with st.expander("Source passages used"):
            for i, doc in enumerate(sources, 1):
                st.markdown(f"**Passage {i}**")
                st.write(doc.page_content)