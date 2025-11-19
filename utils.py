import os
import requests
from io import BytesIO
from typing import List
from PyPDF2 import PdfReader

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Local LLM
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


# ---------------------------------------------------------
# Load & extract PDF text from URLs
# ---------------------------------------------------------
def load_pdfs_from_urls(urls: List[str]) -> List[str]:
    texts = []
    for url in urls:
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            pdf = PdfReader(BytesIO(response.content))

            pdf_text = ""
            for page in pdf.pages:
                pdf_text += page.extract_text() or ""

            if pdf_text.strip():
                texts.append(pdf_text)

        except Exception as e:
            print(f" Error loading PDF from {url}: {e}")

    return texts


# ---------------------------------------------------------
# Create FAISS Vectorstore with HuggingFace embeddings
# ---------------------------------------------------------
def create_vectorstore_from_texts(texts: List[str]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = []
    for text in texts:
        chunks.extend(text_splitter.split_text(text))

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
    return vectorstore


# ---------------------------------------------------------
# Retrieve top-k relevant chunks
# ---------------------------------------------------------
def build_context_from_retrieval(vectorstore, query: str, k: int = 4):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(query)
    return [d.page_content for d in docs]


# ---------------------------------------------------------
# OFFLINE QA — No Groq, No OpenAI
# Using FLAN-T5 (small Local LLM)
# ---------------------------------------------------------
def local_llm_answer(question: str, context: List[str]):
    model_name = "google/flan-t5-base"

    pipe = pipeline(
        "text2text-generation",
        model=model_name,
        tokenizer=model_name,
        max_length=512,
        truncation=True
    )

    context_text = "\n\n".join(context)

    prompt = f"""
Use ONLY the provided context to answer the question.

Context:
{context_text}

Question: {question}

Answer:
"""

    output = pipe(prompt)[0]["generated_text"]
    return output
