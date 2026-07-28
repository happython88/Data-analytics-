import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np

model=SentenceTransformer("all-MiniLM-L6-v2")

st.title("AI PDF Chatbot (Starter)")
pdf=st.file_uploader("Upload PDF",type="pdf")
q=st.text_input("Ask a question")

if pdf:
    reader=PdfReader(pdf)
    text="\n".join([p.extract_text() or "" for p in reader.pages])
    if q:
        chunks=[c for c in text.split("\n") if c.strip()]
        embs=model.encode(chunks)
        qemb=model.encode([q])[0]
        sims=np.dot(embs,qemb)/(np.linalg.norm(embs,axis=1)*np.linalg.norm(qemb))
        idx=int(np.argmax(sims))
        st.subheader("Best Matching Context")
        st.write(chunks[idx])
        st.info("This starter retrieves the most relevant text. Connect an LLM (Ollama/OpenAI) to generate natural-language answers.")
