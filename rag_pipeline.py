import os
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


def retrieve_relevant_chunks(query: str, vectorstore, k=3):
    print(f"Retrieveing relevant chunks for the query: {query}")
    
    results = vectorstore.similarity_search_with_score(query, k=k)
    
    relevant_chunks = []
    for doc, distance_score in results:
        relevant_chunks.append(
            {
                "content": doc.page_content,
                "distance_score": distance_score,
                "metadata": doc.metadata,
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page")
            }
        )
        
    print(f"Retrieved {len(relevant_chunks)} relevant chunks.")
    return relevant_chunks


def generate_prompt(relevant_chunks, query):
    
    context = "\n\n".join([f"Content: {chunk['content']}" for chunk in relevant_chunks])
    
    prompt = f"""
    You are an AI assistant that helps answer questions based on the provided context.
    You will answer professionally and concisely, using the context provided. If the answer is not contained within the context, you should respond with "I don't know."
    You should not make up answers or provide information that is not present in the context.
    You should not use slang, jokes, or humor in your responses. You should not provide any personal opinions or beliefs.
    You should avoid providing information that may be a danger to security, safety, or health. You should not provide any information that may be illegal or unethical.
    
    Query: {query}
    
    Context: {context}
    
    Answer:
    """
    print("Generated prompt for the model.")
    
    return prompt


def generate_answer(prompt, llm):
    print(f"Generating answer using model: {llm.model_name}")
    
    answer = llm.invoke(prompt)
    
    print("Generated answer.")
    
    
    return answer.content


def answer_query(query: str, vectorstore, llm, k=3, verbose=False):
    
    if verbose:
        print(f"Answering query: {query}")
        
    retrieved_chunks = retrieve_relevant_chunks(query, vectorstore, k=k)
    
    if verbose:
        print(f"\nRetieved {len(retrieved_chunks)} relevant chunks:")
        for i, chunk in enumerate(retrieved_chunks, start=1):
            print(f"{i}. Score: {chunk['distance_score']:.4f}")
            print(f"Content: {chunk['content'][:200]}...")
            
    prompt = generate_prompt(retrieved_chunks, query)
    
    if verbose:
        print(f"\nGenerated prompt:\n{prompt}")
        
    answer = generate_answer(prompt, llm)
    
    if verbose:
        print(f"\nGenerated answer:\n{answer}")
        
    return {
        "query": query,
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
        "number_of_retrieved_chunks": len(retrieved_chunks)
    }



#=====================

if __name__ == "__main__":
    from dotenv import load_dotenv
    from pathlib import Path
    
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    
    BASE_DIR = Path(__file__).resolve().parent
    DOCUMENTS_DIR = BASE_DIR / "documents"
    file_path = DOCUMENTS_DIR / "OnTheBrainWinter09.pdf"  # Change this to the path of your document
    
    print("\nLoading vectorestore from persisted Chroma database...")
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    
    print("Loaded vectorestore from persisted Chroma database.")
    
    query = str(input("\nEnter your query: "))
    result = answer_query(query, vectorstore, k=3, verbose=False)
    
    print(f"\nQuery: {result['query']}")
    print(f"\nAnswer: {result['answer']}")
    print(f"\nNumber of retrieved chunks: {result['number_of_retrieved_chunks']}")
    
        