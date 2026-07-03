import streamlit as st
from dotenv import load_dotenv
import os 
import tempfile
from langchain_huggingface import ChatHuggingFace
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
load_dotenv()

os.environ["HUGGINGFACEHUB_API_TOKEN"]=os.getenv("HUGGINGFACEHUB_API_TOKEN")
st.title("Multiple PDF RAG application - using Huggingface model")

uploaded_files=st.file_uploader(
    "Upload files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    doc=[]
    for files in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(files.read())
            loader=PyPDFLoader(tmp.name)
            doc.extend(loader.load())
    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=400)
    splits=splitter.split_documents(doc)

    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
 
    vectordb=FAISS.from_documents(splits,embeddings)
    retriever=vectordb.as_retriever(search_type="mmr")

    from langchain_huggingface import HuggingFaceEndpoint
    from langchain_huggingface import ChatHuggingFace

    hf_llm = HuggingFaceEndpoint(
        repo_id="HuggingFaceH4/zephyr-7b-beta",
        task="conversational",   
        temperature=0.5,
        max_new_tokens=512,
    )

    llm = ChatHuggingFace(llm=hf_llm)

    prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict assistant. "
     "Answer ONLY from the given context. "
     "If the answer is not in the context, say "
     "'I cannot find the answer in the provided documents.' "
     "Do NOT use outside knowledge."),
    
    ("human",
     "Context: {context}\n\nQuestion: {question}")
])

    output=StrOutputParser()
    question=st.text_input("Ask your question ?")
    if question:
        res=retriever.invoke(question)
        context="\n\n".join([dock.page_content for dock in res])
        chain=prompt|llm | output
        response = chain.invoke({
            "context": context,
            "question": question
        })

        st.write(response)