import os
from scripts.ingest_csv import process_csv_data
from scripts.ingest_pdf import process_pdf_data
from scripts.generate_embeddings import store_embeddings
from scripts.query_rag import query_rag

if __name__ == "__main__":
    print("\n🤖 Real Estate RAG Assistant (LLaMA 3 via Groq) 🤖")
    print("Type 'exit' to quit\n")

    # Process and embed data once
    if not os.path.exists("embeddings/chroma_db"):
        print("[INFO] Processing and embedding data...")
        csv_data = process_csv_data("data/properties.csv")
        pdf_chunks = process_pdf_data("data/guidelines.pdf")
        store_embeddings(csv_data, pdf_chunks)
    else:
        print("[INFO] Using existing embeddings.")

    # Start CLI
    while True:
        query = input("\nAsk your real estate question: ")
        if query.lower() in ["exit", "quit"]:
            break
        print("\n[Assistant]:")
        print(query_rag(query))