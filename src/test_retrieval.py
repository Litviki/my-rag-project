from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # загружает .env

CHROMA_PATH = Path("data/chroma")
COLLECTION_NAME = "enterprise_docs"

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(persist_directory=str(CHROMA_PATH), embedding_function=embeddings, collection_name=COLLECTION_NAME)

retriever = db.as_retriever(search_kwargs={"k": 6})

query = "What are the key principles of the AWS Well-Architected Framework?"

docs = retriever.invoke(query)

print(f"Found {len(docs)} relevant chunks:\n")
for i, doc in enumerate(docs, 1):
    print(f"{i}. Source: {doc.metadata['source']} (page {doc.metadata.get('page', 'N/A')})")
    print(f"Content preview: {doc.page_content[:300]}...\n")