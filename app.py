import streamlit as st
import PyPDF2
import faiss
import numpy as np
from transformers import pipeline
import google.generativeai as genai

GOOGLE_API_KEY="AIzaSyDGgZR_Uux2ta7iXew0NoktvLfkHOPP9XI"
genai.configure(api_key=GOOGLE_API_KEY)

def get_embedding(text_list):
    result=genai.embed_content(model="models/text-embedding-004", content=text_list)
    return np.array(result["embedding"], dtype="float32")

def read_pdf(file):
    reader=PyPDF2.PdfReader(file)
    text=""
    for page in reader.pages:
        t=page.extract_text()
        if t:
            text+= t+ "\n"
    return text

def chunk(text,size=800):
    return [text[i:i+size] for i in range(0,len(text),size)]

@st.cache_resource
def get_generator():
    return pipeline("text2text-generation",model="google/flan-t5-small")

st.title("ragapp")
file=st.file_uploader("upload pdf", type=["pdf"])
if file:
    text=read_pdf(file)
    st.write("pdfloaded")
    chunks=chunk(text)
    st.write(f"created {len(chunks)} chunks")
    all_embeddings=[]
    for ch in chunks:
        emb=get_embedding(ch)
        all_embeddings.append(emb)
    embeddings=np.array(all_embeddings).astype("float32")
    index=faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    st.success("fiass index ready")
    gen=get_generator()
    if st.button("summarize document"):
        q_emb=get_embedding("summarize")
        _,idx=index.search(np.array([q_emb]),3)
        context=" ".join(chunks[i] for i in idx[0])
        result=gen(f"Summarize:\n{context}", max_length=200)[0]["generated_text"]
        st.subheader("summary")
        st.write(result)
    question=st.text_input("ask a question")
    if st.button("get answer") and question.strip():
        q_emb=get_embedding(question)
        _,idx=index.search(np.array([q_emb]),3)
        context=" ".join(chunks[i] for i in idx[0])
        prompt=f"Context:{context}\nQuestion: {question}\nAnswer:"
        answer=gen(prompt,max_length=200)[0]["generated_text"]
        st.subheader("answer")
        st.write(answer)    