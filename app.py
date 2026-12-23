import streamlit as st
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag_pipeline import answer_query, generate_prompt, generate_answer, retrieve_relevant_chunks

load_dotenv()

@st.cache_resource
def load_backend():
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    
    llm = ChatOpenAI(
    model_name="gpt-4o-mini",
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.2,
    max_tokens=512
    )
    
    return vectorstore, llm

vectorstore, llm = load_backend()

# Configure Streamlit page
st.set_page_config(
    page_title="Medical RAG Chatbot",
    page_icon="🩺",
    layout="centered"
)

# App title
st.title("🩺 Medical AI Assistant")
st.write("Ask me a medical question!")

# initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        

# Accept user input
if prompt := st.chat_input("Enter your medical question..."):
    # Display user question
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # Store user question
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    
    # Generate answer from OpenAI
    with st.chat_message("assistant"):
        
        with st.spinner("Thinking..."):
            
            response = answer_query(prompt, vectorstore=vectorstore, llm=llm, k=3, verbose=False)
            
            answer = response["answer"]
            
            st.markdown(answer)
            
            if answer != "I don't know.":
                with st.expander("Show Sources"):
                
                    st.subheader("Sources")
                
                    unique_sources = set()
                
                    for chunk in response["retrieved_chunks"]:
                    
                        source = Path(chunk.get("source", "Unknown")).name
                        page = chunk.get("page")
                        unique_sources.add((source, page))
                    
                    for source, page in sorted(unique_sources):
                        
                        if page is not None:
                            st.write(f"Source: {source}, Page: {page + 1}")
                            
                        else:
                            st.write(f"Source: {source}")
            
            
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })