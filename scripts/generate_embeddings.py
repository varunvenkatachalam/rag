import os
from sentence_transformers import SentenceTransformer #type:ignore
import chromadb #type:ignore
from chromadb import PersistentClient #type:ignore

client = PersistentClient(path="embeddings/chroma_db")
collection = client.get_or_create_collection("real_estate")

model = SentenceTransformer("BAAI/bge-small-en", use_auth_token=os.getenv("HF_TOKEN"))


def embed(texts):
    contents = [t["content"] for t in texts]
    embeddings = model.encode(contents, convert_to_numpy=True)
    return embeddings

def store_embeddings(csv_data, pdf_data):
    all_data = csv_data + pdf_data
    embeddings = embed(all_data)
    for i, (item, emb) in enumerate(zip(all_data, embeddings)):
        collection.add(
            documents=[item["content"]],
            metadatas=[item["metadata"]],
            ids=[f"doc_{i}"],
            embeddings=[emb.tolist()]
        )