import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# --- UI SETUP ---
st.set_page_config(page_title="RAG Microproject", page_icon="🤖")
st.title("📄 Chat with your PDF")

# --- API KEY HANDLING ---
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

with st.sidebar:
    st.header("Setup")
    if not api_key:
        api_key = st.text_input("Enter Google Gemini API Key:", type="password")
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
    else:
        st.success("API Key Loaded!")
        
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload a PDF Document", type=["pdf"])

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- RAG PIPELINE FUNCTION ---
@st.cache_resource
def setup_rag_pipeline(pdf_file):
    # 1. Save uploaded file temporarily so PyPDFLoader can read it
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(pdf_file.read())
        temp_path = temp_file.name

    # 2. Ingestion & Chunking
    loader = PyPDFLoader(temp_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    # 3. Embedding & Vector DB
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_db = Chroma.from_documents(documents=chunks, embedding=embeddings)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # 4. LLM Chain
    llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0)
    system_prompt = (
        "You are a helpful AI assistant. Use the following retrieved context to answer the user's question. "
        "If you don't know the answer based on the context, say that you don't know."
        "\n\nContext:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

# --- MAIN APP LOGIC ---
if uploaded_file and api_key:
    with st.spinner("Processing PDF and building database..."):
        rag_chain = setup_rag_pipeline(uploaded_file)
        st.success("Database ready! You can now chat with your document.")
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input box
    if user_query := st.chat_input("Ask a question about your PDF..."):
        # Display user message
        st.chat_message("user").markdown(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})

        # Generate AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = rag_chain.invoke({"input": user_query})
                answer = response["answer"]
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
elif not api_key:
    st.info("Please enter your API Key in the sidebar to begin.")
else:
    st.info("Please upload a PDF in the sidebar to begin.")