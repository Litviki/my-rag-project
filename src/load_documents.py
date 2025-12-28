import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings  # или другой
from langchain_anthropic import AnthropicLLM  # для теста позже
from langchain_chroma import Chroma

load_dotenv()  # загружает .env

# Пути
RAW_DATA_DIR = Path("data/raw")
CHROMA_PATH = Path("data/chroma")
COLLECTION_NAME = "enterprise_docs"

def load_documents():
    """Загружает все PDF из data/raw"""
    documents = []
    for pdf_path in RAW_DATA_DIR.glob("*.pdf"):
        print(f"Loading {pdf_path.name}...")
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = pdf_path.name
        documents.extend(docs)
    print(f"Loaded {len(documents)} pages from {len(list(RAW_DATA_DIR.glob('*.pdf')))} PDFs")
    return documents

def split_documents(documents):
    """Чанкинг с overlap"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # ~800-1000 токенов
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks

def create_vector_store(chunks):
    """Embeddings + Chroma"""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")  # требует OPENAI_API_KEY в .env
    
    # Если БД уже есть — загружаем, иначе создаём
    if os.path.exists(CHROMA_PATH):
        db = Chroma(persist_directory=str(CHROMA_PATH), embedding_function=embeddings, collection_name=COLLECTION_NAME)
        db.add_documents(chunks)
        print("Added to existing DB")
    else:
        db = Chroma.from_documents(
            chunks,
            embeddings,
            persist_directory=str(CHROMA_PATH),
            collection_name=COLLECTION_NAME
        )
        print("Created new DB")
    
    print(f"Vector store saved to {CHROMA_PATH}")

if __name__ == "__main__":
    docs = load_documents()
    chunks = split_documents(docs)
    create_vector_store(chunks)