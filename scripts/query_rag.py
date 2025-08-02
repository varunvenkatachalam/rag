import os
import chromadb #type:ignore
from chromadb import PersistentClient #type:ignore
from groq import Groq #type:ignore
from sentence_transformers import SentenceTransformer #type:ignore
from dotenv import load_dotenv #type:ignore

load_dotenv()


client = PersistentClient(path="embeddings/chroma_db")

collection = client.get_or_create_collection("real_estate")

model = SentenceTransformer("BAAI/bge-small-en", use_auth_token=os.getenv("HF_TOKEN"))


def query_rag(user_query):
    # Embed query using local embedding model
    query_embedding = model.encode(user_query).tolist()

    # Retrieve top 5
    results = collection.query(query_embeddings=[query_embedding], n_results=5)
    contexts = [doc for doc in results["documents"][0]]

    prompt = f"""
    You are an intelligent assistant for a real estate platform.
    Based on the context below, answer the user's question clearly and with structured details.

    Context:
    {chr(10).join(contexts)}

    Question: {user_query}
    Provide your answer in well-formatted bullet points if applicable.
    """

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    chat_resp = client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[{"role": "user", "content": prompt}]
    )

    return chat_resp.choices[0].message.content