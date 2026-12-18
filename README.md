# Local RAG Q&A

Ask questions about any webpage using a fully local LLM. Nothing is sent to a paid API.

## What I changed
- Reconfigured the pipeline to run Llama 3.2 so it works on an 8 GB RAM laptop
- Debugged embedding failures and moved embeddings to nomic-embed-text, since Llama 3.2 cannot create embeddings


## How it works
Webpage -> split into chunks -> embeddings -> find chunks closest to the question -> Llama 3.2 answers from those chunks

## Run it
1. Install [Ollama](https://ollama.com/download)
2. ollama pull llama3.2
3. ollama pull nomic-embed-text
4. pip install -r requirements.txt
5. streamlit run llama3.1_local_rag.py

## Roadmap
PDF upload, source passages shown with each answer, a "not found" reply, an accuracy test, a nicer interface

## Acknowledgements
Started from `rag_tutorials/llama3.1_local_rag` in [awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps) (Apache-2.0).