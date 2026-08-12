import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Attempt to load from .env file
load_dotenv()

# --- NEW: SAFETY CHECK ---
# If it can't find the .env file, it asks you directly in the CMD
if not os.getenv("GOOGLE_API_KEY"):
    print("\n⚠️  WARNING: Could not find the .env file (it might be named .env.txt).")
    fallback_key = input("Please paste your Google Gemini API key here and press Enter: ")
    os.environ["GOOGLE_API_KEY"] = fallback_key.strip()
    print("API Key loaded successfully!\n")

# --- DAY 2: DOCUMENT INGESTION ---
pdf_path = "sample.pdf"  
print(f"Loading '{pdf_path}'...")
loader = PyPDFLoader(pdf_path)
documents = loader.load()

# --- DAY 3: CHUNKING ---
print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)
print(f"Split the document into {len(chunks)} chunks.")

# --- DAY 4: EMBEDDINGS & VECTOR STORAGE ---
print("Initializing Google Gemini Embeddings...")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

print("Creating Chroma Vector Database... (This might take a minute)")
vector_db = Chroma.from_documents(
    documents=chunks, 
    embedding=embeddings, 
    persist_directory="./chroma_db"
)

print("Success! Vector database created and saved to the 'chroma_db' folder.")