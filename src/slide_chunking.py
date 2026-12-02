from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

BASE_DIR = Path(__file__).resolve().parent.parent
file_path = BASE_DIR / "data" / "PhilipsDoc.pdf"

# Load PDF
loader = PyPDFLoader(str(file_path))

# Load only the first 100 pages (slides)
slides = []

for page in loader.lazy_load():
    if len(slides) == 100:
        break

    slides.append(page)

print("Total slides loaded:", len(slides))

# Each page is treated as one chunk
chunks = slides

print("Total chunks generated:", len(chunks))

# Inspect first chunk
print("\nFirst slide content:")
print(chunks[0].page_content)

print("\nFirst slide metadata:")
print(chunks[0].metadata)

# Inspect chunk sizes
print("\nFirst 5 chunk sizes:")
for i, chunk in enumerate(chunks[:5]):
    print(f"Slide {i + 1}: {len(chunk.page_content)} characters")