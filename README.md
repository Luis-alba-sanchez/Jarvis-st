Jarvis-st
=========

Overview
--------
Jarvis-st is a simple Streamlit-based PDF chatbot that lets you upload one or more PDFs, index their contents into a vector database, and ask natural-language questions about the documents. The app uses embeddings to convert text into vectors and a language model (LLM) to generate answers, optionally streaming model output to the UI.

Quick start
-----------

- Install Ollama at https://ollama.com/download and pull a model of your choice, a little and simple LLM is sufficient
- Create and activate your Conda environment:

```powershell
conda create -n env_name python=3.10
conda activate env_name
conda install -c conda-forge faiss-gpu # if you have the necessary cuda installs, else pip install faiss to install cpu version
pip install streamlit pypdf langchain langchain-community
pip install -U langchain-ollama
```

- Run the app:

```powershell
streamlit run main.py
```

- Upload PDFs in the sidebar, ask questions in the chat box.

Files
-----
- `main.py`: Streamlit app UI and main logic.
- `utils.py`: PDF parsing, document chunking, FAISS vector index creation, caching helpers.
- `requirements.txt`: Python dependencies.

Key concepts
------------
**What is an LLM?**
- A *Large Language Model (LLM)* is a neural network trained on large amounts of text to generate and understand human-like language. LLMs can answer questions, summarize text, translate, and generate code or natural language responses.

**What is Ollama?**
- *Ollama* is an inference/runtime tool and ecosystem that can host and serve LLMs locally or remotely. In this project, the `langchain-ollama` integration provides an interface to invoke Ollama-served models from Python.

**What is LangChain?**
- *LangChain* is a library that helps you build applications with LLMs by providing abstractions for prompts, chains, tools, document loaders, text splitters, vectorstores, and callback handlers (useful for streaming output or logging).

**What is RAG (Retrieval-Augmented Generation)?**
- *RAG* is a pattern that augments an LLM's generation with externally retrieved information. In this app the workflow is:
  - Convert PDF content into documents and then into embeddings.
  - Store embeddings in a vectorstore (FAISS) for similarity search.
  - When the user asks a question, retrieve the most relevant document chunks from the vectorstore.
  - Provide those retrieved chunks as extra context (prompt augmentation) to the LLM so it can generate more accurate, factual answers grounded in the documents.

Notes and troubleshooting
-------------------------
- The FAISS vector index is not pickle-serializable. `create_vectordb()` is cached using `streamlit`'s `@st.cache_resource` to avoid pickling errors.
- Streaming behavior depends on your LLM integration and LangChain version. If streaming callbacks are unavailable, the app falls back to a chunked progressive reveal of the full response.
- To clear Streamlit's cache:

```powershell
streamlit cache clear
```

Security and privacy
--------------------
- Uploaded PDFs are processed locally in memory in this app. You can upload sensitive documents unless you control the environment.
- If you point the app to remote LLM services, be mindful of data sent to third-party APIs.

Next improvements
-----------------
- Add persistent vector DB storage for larger datasets.
- Improve streaming UX and token-level formatting.
- Add unit tests around PDF parsing and indexing.

