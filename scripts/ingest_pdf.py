import fitz  # PyMuPDF #type:ignore

def process_pdf_data(path, chunk_size=300):
    doc = fitz.open(path)
    text = "".join([page.get_text() for page in doc])
    words = text.split()
    chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
    return [{"content": chunk, "metadata": {"type": "policy"}} for chunk in chunks]