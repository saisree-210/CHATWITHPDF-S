import streamlit as st
from PyPDF2 import PdfReader

from utils import (
    load_pdfs_from_urls,
    create_vectorstore_from_texts,
    build_context_from_retrieval,
    local_llm_answer
)

st.set_page_config(page_title="Offline PDF RAG", layout="wide")
st.title("📚  Chat with PDFs using RAG & LLM")

st.write("""
Upload PDFs or paste URLs.  
Everything runs **locally** using FAISS + HuggingFace.
""")

# URL input
urls_text = st.text_area("PDF URLs (one per line)", height=120)

# File upload
uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

# Session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
    st.session_state.sources = []


# -----------------------------
# Process PDFs
# -----------------------------
if st.button("Process PDFs"):
    all_texts = []
    urls = [u.strip() for u in urls_text.splitlines() if u.strip()]

    try:
        if urls:
            with st.spinner("Downloading PDFs..."):
                texts_from_urls = load_pdfs_from_urls(urls)
                all_texts.extend(texts_from_urls)
                st.success(f"Loaded {len(texts_from_urls)} PDFs from URLs.")

        if uploaded_files:
            with st.spinner("Reading uploaded files..."):
                for file in uploaded_files:
                    pdf = PdfReader(file)
                    txt = ""
                    for page in pdf.pages:
                        txt += page.extract_text() or ""
                    all_texts.append(txt)
                st.success(f"Loaded {len(uploaded_files)} local PDFs.")

        if not all_texts:
            st.warning("No PDFs found.")
        else:
            with st.spinner("Building embeddings..."):
                vectorstore = create_vectorstore_from_texts(all_texts)
                st.session_state.vectorstore = vectorstore
                st.success("PDFs indexed successfully.")

    except Exception as e:
        st.error(f"Error: {e}")


# -----------------------------
# Ask questions
# -----------------------------
if st.session_state.vectorstore:
    q = st.text_input("Ask a question about the PDFs:")

    if q:
        with st.spinner("Retrieving context..."):
            ctx = build_context_from_retrieval(st.session_state.vectorstore, q, k=4)

        if not ctx:
            st.warning("No relevant content found.")
        else:
            with st.spinner("Generating answer locally..."):
                answer = local_llm_answer(q, ctx)

            st.write("### Answer:")
            st.write(answer)

            st.write("---")
            st.write("### Retrieved Context:")
            for i, c in enumerate(ctx, 1):
                st.write(f"**Chunk {i}:** {c[:600]}")
