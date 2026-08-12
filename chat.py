import os
from dotenv import load_dotenv

# NEW IMPORTS FOR DAY 5 & 6
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma  # <-- UPDATED CHROMA IMPORT
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Load API Key
load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = input("Please paste your Google Gemini API key: ").strip()

# --- DAY 5: THE RETRIEVER ---
print("\n1. Loading Vector Database from 'chroma_db' folder...")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Load the existing database from your local disk
vector_db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vector_db.as_retriever(search_kwargs={"k": 3})

# --- DAY 6: BUILDING THE AI CHAIN ---
print("2. Waking up Gemini LLM (The Brain)...")
# FIX: Added '-latest' to ensure it always pulls the currently active Google model
llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0)

system_prompt = (
    "You are a helpful AI assistant. Use the following retrieved context to answer the user's question. "
    "If you don't know the answer based on the context, say that you don't know. "
    "Keep your answer concise and strictly based on the provided text."
    "\n\nContext:\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# --- TERMINAL TEST DRIVE ---
print("\n" + "="*50)
print("🤖 RAG SYSTEM ONLINE - CHAT WITH YOUR DATA")
print("="*50)

user_query = input("\nAsk a question about your PDF: ")

print("\nSearching database and reading context...")
response = rag_chain.invoke({"input": user_query})

print("\n" + "-"*20 + " ANSWER " + "-"*20)
print(response["answer"])
print("-"*48 + "\n")