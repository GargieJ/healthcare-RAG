from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

# Find project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# PDF location
file_path = BASE_DIR / "data" / "PhilipsDoc.pdf"

# Check file
if not file_path.exists():
    raise FileNotFoundError(f"PDF not found: {file_path}")

# Initialize loader
loader = PyPDFLoader(str(file_path))

# Load PDF
documents = loader.load()

# Select first 100 pages
documents = documents[:100]

# Display results
print("Pages loaded:", len(documents))

print("\nFirst page content:")
print(documents[0].page_content[:1000])

print("\nFirst page metadata:")
print(documents[0].metadata)