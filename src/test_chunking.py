
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
The DreamWear mask is intended for CPAP therapy.

Before using the mask, inspect it for damage.

Clean the mask daily using warm water and mild soap.

Replace damaged components immediately.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_text(text)

print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {index} ---")
    print(chunk)
    print("Characters:", len(chunk))
