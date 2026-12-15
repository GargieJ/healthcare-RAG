import sys
import asyncio
import logging
import time
from pathlib import Path

import streamlit as st


# ==========================================
# 1. LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
    datefmt="%H:%M:%S"
)

logger = logging.getLogger("PhilipsRAG")


# ==========================================
# 2. PROJECT IMPORTS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from src.philips_agent.pipeline import PhilipsRAGPipeline


# ==========================================
# 3. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Philips Healthcare AI Assistant",
    page_icon="🥼",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 4. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1150px;
    }

    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #087E8B;
        margin-bottom: 0;
    }

    .subtitle {
        color: #64748b;
        font-size: 1rem;
        margin-top: 5px;
    }

    .info-card {
        background-color: #F0F9FA;
        padding: 18px;
        border-radius: 12px;
        border-left: 4px solid #087E8B;
        margin-bottom: 20px;
    }

    .stChatMessage {
        border-radius: 12px;
    }

    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        padding: 12px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. PRODUCT CATALOGUE
# ==========================================

PRODUCTS = [
    "DreamStation Cellular Modem",
    "DreamWear Full Face Mask",
    "DreamWear Silicone Pillows Mask",
    "IntraSight Plus",
    "Pegasys",
    "Philips Ultrasound Products",
    "Pinnacle3",
    "Wisp Nasal Mask and Wisp Youth Nasal Mask",
    "Wisp Pediatric Nasal Mask"
]


# ==========================================
# 6. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# Persistent event loop for asynchronous ADK operations.
if "event_loop" not in st.session_state:
    st.session_state.event_loop = asyncio.new_event_loop()

# Initialize pipeline once per Streamlit session.
if "pipeline" not in st.session_state:
    st.session_state.pipeline = PhilipsRAGPipeline()

# Create a persistent query-rewriter session.
if "pipeline_session_id" not in st.session_state:

    st.session_state.pipeline_session_id = (
        st.session_state.event_loop.run_until_complete(
            st.session_state.pipeline.create_session()
        )
    )


# ==========================================
# 7. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🥼 Philips AI")

    st.caption("Healthcare Manual Assistant")

    st.divider()

    st.subheader("Product Filter")

    selected_product = st.selectbox(
        "Choose a product",
        options=["All Philips Products"] + PRODUCTS
    )

    if selected_product == "All Philips Products":
        product_filter = None
    else:
        product_filter = selected_product

    st.divider()

    st.subheader("Knowledge Base")

    st.metric("Indexed Chunks", "1,885")
    st.metric("Product Categories", "9")
    st.metric("Source Documents", "10")

    st.divider()

    st.subheader("Technology")

    st.caption("🧠 Google Gemini")
    st.caption("🔎 Semantic Search")
    st.caption("🗄️ ChromaDB")
    st.caption("📚 Philips Product Manuals")
    st.caption("🤖 Google ADK Multi-Agent Pipeline")

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        logger.info("CLEAR CONVERSATION REQUESTED")

        st.session_state.messages = []

        # Start a fresh conversation with a fresh pipeline.
        st.session_state.pipeline = PhilipsRAGPipeline()

        st.session_state.pipeline_session_id = (
            st.session_state.event_loop.run_until_complete(
                st.session_state.pipeline.create_session()
            )
        )

        logger.info("CONVERSATION RESET COMPLETED")

        st.rerun()

    st.caption(
        "This assistant provides information from indexed "
        "product manuals. Always follow the manufacturer's "
        "official instructions."
    )


# ==========================================
# 8. MAIN HEADER
# ==========================================

st.markdown(
    '<p class="main-title">Philips Healthcare AI Assistant</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">'
    'Ask questions and retrieve answers grounded in Philips '
    'healthcare product manuals.'
    '</p>',
    unsafe_allow_html=True
)

st.write("")

st.markdown("""
<div class="info-card">
    <strong>Welcome!</strong><br>
    Ask questions about product usage, cleaning, setup,
    troubleshooting, and other information covered in the manuals.
    Answers are generated using retrieved manual excerpts.
</div>
""", unsafe_allow_html=True)


# ==========================================
# 9. HELPER: DISPLAY RAG METADATA
# ==========================================

def display_result_metadata(result):

    # Model information
    if result.get("model_used"):

        st.caption(
            f"Generated using: {result['model_used']}"
        )

    # Citation verification
    verification = result.get(
        "citation_verification", {}
    )

    total = verification.get("total_citations", 0)

    verified = len(
        verification.get("verified_citations", [])
    )

    if total > 0 and verification.get("all_citations_valid"):

        st.success(
            f"Reference check: {verified}/{total} citations "
            "match retrieved source pages."
        )

    elif total > 0:

        st.warning(
            f"Reference check: {verified}/{total} citations "
            "match retrieved source pages."
        )

    else:

        st.info("No citations detected in this answer.")

    # Retrieved source passages
    chunks = result.get("retrieved_chunks", [])

    if chunks:

        with st.expander(
            f"📚 View retrieved passages ({len(chunks)})"
        ):

            for index, chunk in enumerate(chunks, start=1):

                st.markdown(f"**Passage {index}**")

                col1, col2 = st.columns(2)

                with col1:

                    st.caption(
                        f"Source: {chunk.get('source_file')}"
                    )

                with col2:

                    st.caption(
                        f"Page: {chunk.get('page_number')}"
                    )

                st.caption(
                    f"Product: {chunk.get('product_name')}"
                )

                score = chunk.get(
                    "similarity_score", 0.0
                )

                st.progress(
                    max(0.0, min(1.0, score))
                )

                st.caption(
                    f"Similarity: {score:.4f}"
                )

                st.write(chunk.get("text", ""))

                if index < len(chunks):
                    st.divider()


# ==========================================
# 10. DISPLAY PREVIOUS MESSAGES
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and "result" in message
        ):

            result = message["result"]

            # Only ANSWERED responses have RAG metadata.
            if result.get("rag_result"):

                display_result_metadata(
                    result["rag_result"]
                )

            elif result.get("status"):

                st.caption(
                    f"Pipeline status: {result['status']}"
                )


# ==========================================
# 11. CHAT INPUT
# ==========================================

question = st.chat_input(
    "Ask something about Philips product manuals..."
)


# ==========================================
# 12. PROCESS USER QUESTION
# ==========================================

if question:

    request_start = time.perf_counter()

    logger.info(
        "STREAMLIT REQUEST STARTED | Question: %s",
        question
    )

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate response using the complete ADK pipeline.
    with st.chat_message("assistant"):

        with st.spinner(
            "Understanding your question and checking Philips manuals..."
        ):

            try:

                logger.info(
                    "STREAMLIT | SUBMITTING QUESTION TO PIPELINE"
                )

                pipeline_result = (
                    st.session_state.event_loop.run_until_complete(
                        st.session_state.pipeline.ask(
                            session_id=st.session_state.pipeline_session_id,
                            question=question,
                            product_filter=product_filter
                        )
                    )
                )

                logger.info(
                    "STREAMLIT | PIPELINE RETURNED SUCCESSFULLY"
                )

                answer = pipeline_result.get(
                    "answer",
                    "Unable to generate an answer."
                )

                status = pipeline_result.get("status")

                # Display answer
                st.markdown(answer)

                # Display RAG metadata only when retrieval ran.
                rag_result = pipeline_result.get("rag_result")

                if rag_result:

                    display_result_metadata(rag_result)

                else:

                    st.caption(
                        f"Pipeline status: {status}"
                    )

                # Save complete pipeline result.
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "result": pipeline_result
                })

            except Exception:

                logger.exception(
                    "STREAMLIT | HEALTHCARE RAG PIPELINE FAILED"
                )

                st.error(
                    "Something went wrong while processing your "
                    "question. Please check the terminal for details."
                )

            finally:

                total_duration = (
                    time.perf_counter() - request_start
                )

                logger.info(
                    "STREAMLIT REQUEST FINISHED | Total duration: %.2f seconds",
                    total_duration
                )