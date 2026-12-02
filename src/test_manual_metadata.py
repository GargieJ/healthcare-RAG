
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
MANUALS_DIR = BASE_DIR / "data" / "manuals"

# Document information maintained separately from PDF extraction.
DOCUMENT_INFO = {
    "Philips1.pdf": {
        "product_name": "IntraSight Plus",
        "product_family": "IntraSight",
        "document_type": "customer_release_notes",
    },
    "Philips2.pdf": {
        "product_name": "Pegasys",
        "product_family": "Pegasys",
        "document_type": "dicom_conformance_statement",
    },
    "Philips3.pdf": {
        "product_name": "IntraSight Plus",
        "product_family": "IntraSight",
        "document_type": "instructions_for_use",
    },
    "Philips4.pdf": {
        "product_name": "Pinnacle3",
        "product_family": "Pinnacle3",
        "document_type": "dicom_conformance_statement",
    },
    "Philips5.pdf": {
        "product_name": "Philips Ultrasound Products",
        "product_family": "Ultrasound",
        "document_type": "regulatory_notice",
    },
    "Philips6.pdf": {
        "product_name": "DreamWear Full Face Mask",
        "product_family": "DreamWear",
        "document_type": "instructions_for_use",
    },
    "Philips7.pdf": {
        "product_name": "DreamWear Silicone Pillows Mask",
        "product_family": "DreamWear",
        "document_type": "instructions_for_use",
    },
    "Philips8.pdf": {
        "product_name": "Wisp Nasal Mask and Wisp Youth Nasal Mask",
        "product_family": "Wisp",
        "document_type": "instructions_for_use",
    },
    "Philips9.pdf": {
        "product_name": "Wisp Pediatric Nasal Mask",
        "product_family": "Wisp",
        "document_type": "instructions_for_use",
    },
    "Philips10.pdf": {
        "product_name": "DreamStation Cellular Modem",
        "product_family": "DreamStation",
        "document_type": "installation_and_operation_guide",
    },
}

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True
)

all_chunks = []

for pdf_path in sorted(MANUALS_DIR.glob("*.pdf")):
    if pdf_path.name not in DOCUMENT_INFO:
        print("Skipping unregistered file:", pdf_path.name)
        continue

    pages = PyPDFLoader(str(pdf_path)).load()

    document_metadata = DOCUMENT_INFO[pdf_path.name]

    for page in pages:
        if not page.page_content.strip():
            continue

        page.metadata.update({
            "source_file": pdf_path.name,
            "product_name": document_metadata["product_name"],
            "product_family": document_metadata["product_family"],
            "document_type": document_metadata["document_type"],
            "language": "English",
        })

    non_empty_pages = [
        page for page in pages
        if page.page_content.strip()
    ]

    chunks = splitter.split_documents(non_empty_pages)
    all_chunks.extend(chunks)

print("Total chunks:", len(all_chunks))
print("\nSample chunk metadata:")

for chunk in all_chunks[:3]:
    print("\nContent preview:", chunk.page_content[:150])
    print("Metadata:", chunk.metadata)
