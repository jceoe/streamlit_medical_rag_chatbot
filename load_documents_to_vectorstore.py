from langchain_community.document_loaders import UnstructuredMarkdownLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from openai import OpenAI
import os
import sys
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

def load_documents_to_vectorstore(documents_path: str):
    
    print(f"Loading documents from {documents_path}")
    
    if documents_path.endswith(".txt"):
        loader = TextLoader(documents_path)
        
    elif documents_path.endswith(".md"):
        loader = UnstructuredMarkdownLoader(documents_path)
        
    elif documents_path.endswith(".pdf"):
        loader = PyPDFLoader(documents_path)
        
    else:
        raise ValueError(f"Unsupported file type: {documents_path}")
    
    
    documents = loader.load()
    
    
    print(f"Loaded {len(documents)} documents")
    
    
    # Split the documents into chunks
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    
    document_chunks = text_splitter.split_documents(documents)
    
    print(f"Split documents into {len(document_chunks)} chunks")
    
    
    
    # Create embeddings for the document chunks
    
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    print("Created embeddings for document chunks")
    
    
    
    # Create a Chroma vector store and add the document chunks to it
    
    vectorstore = Chroma.from_documents(
        documents=document_chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    print("Created Chroma vector store and added document chunks to it")
    
    return vectorstore

if __name__ == "__main__":
    
    
    api_key = os.getenv("OPENAI_API_KEY")
    
    BASE_DIR = Path(__file__).resolve().parent
    DOCUMENTS_DIR = BASE_DIR / "documents"
    file_path = DOCUMENTS_DIR / "OnTheBrainWinter09.pdf"  # Change this to the path of your document
    
    vectorestore = load_documents_to_vectorstore(str(file_path))