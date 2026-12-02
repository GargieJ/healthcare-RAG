
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "data" / "manuals" / "Philips6.pdf"

loader = PyPDFLoader(str(PDF_PATH))
pages = loader.load()

print("Total pages loaded:", len(pages))

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True
)

chunks = splitter.split_documents(pages)

print("Total chunks generated:", len(chunks))

for index, chunk in enumerate(chunks[:5], start=1):
    print(f"\n{'=' * 60}")
    print(f"CHUNK {index}")
    print(f"{'=' * 60}")
    print("Page:", chunk.metadata.get("page", 0) + 1)
    print("Characters:", len(chunk.page_content))
    print("Content:\n", chunk.page_content[:500])
