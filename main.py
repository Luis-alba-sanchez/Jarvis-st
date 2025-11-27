# Local imports
import os
from utils import get_index_for_pdf, create_vectordb, prompt_template

# Third-party imports
from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings
import streamlit as st



# Set the model name
MODEL_LLM = "qwen3-vl:8b"
MODEL_EMBEDDING = "dengcao/Qwen3-Embedding-0.6B:Q8_0"


def main(model, embeddings):

    st.title("Jarvis PDF Chatbot 🤖📄")

    with st.sidebar:
        st.header("Upload your PDFs")
        pdf_files = st.file_uploader("load a pdf for the vector db", type="pdf", accept_multiple_files=True)
    
    if pdf_files:
        pdf_file_names = [file.name for file in pdf_files]
        st.session_state["vectordb"] = create_vectordb(pdf_files, pdf_file_names, embeddings)

    # Get the current prompt from the session state or set a default value
    prompt = st.session_state.get("prompt", [{"role": "system", "content": "none"}])

    # Display previous chat messages
    for message in prompt:
        if message["role"] != "system":
            with st.chat_message(message["role"]):
                st.write(message["content"])
    
    # Get the user's question using Streamlit's chat input
    question = st.chat_input("Ask anything")

    # Handle the user's question
    if question:
        vectordb = st.session_state.get("vectordb", None)
        if not vectordb:
            with st.chat_message("assistant"):
                st.write("You need to provide a PDF")
                st.stop()

        # Search the vectordb for similar content to the user's question
        search_results = vectordb.similarity_search(question, k=3)
        pdf_extract = "/n ".join([result.page_content for result in search_results])

        # Update the prompt with the pdf extract
        prompt[0] = {
            "role": "system",
            "content": prompt_template(extra_context=pdf_extract),
        }

        # Add the user's question to the prompt and display it
        prompt.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        # Display an empty assistant message while waiting for the response
        with st.chat_message("assistant"):
            botmsg = st.empty()

        # Use Ollama's model to generate a response
        response_stream = model.stream(prompt_template(extra_context=pdf_extract + question))
        full_response = ""
        for chunk in response_stream:
            full_response += chunk
            botmsg.write(full_response)

        # Add the assistant's response to the prompt
        prompt.append({"role": "assistant", "content": full_response})

        # Store the updated prompt in the session state
        st.session_state["prompt"] = prompt


if __name__ == "__main__":

    # Initialize the LLM and embedding model with Ollama
    model = OllamaLLM(model=MODEL_LLM)
    embeddings = OllamaEmbeddings(model=MODEL_EMBEDDING)

    # Initialize session state variables
    if "vectordb" not in st.session_state:
        st.session_state["vectordb"] = None

    main(model, embeddings)