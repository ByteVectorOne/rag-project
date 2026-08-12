#  AI-Powered PDF Assistant (RAG System)

A Retrieval-Augmented Generation (RAG) application built with Python, LangChain, and Streamlit. This tool allows users to upload any PDF document and instantly chat with it, extracting precise answers using Google's Gemini LLM.

Built as a Third-Year B.E. AIML Microproject.

##  Architecture
1. **Ingestion:** Uploads and parses PDF documents using `PyPDFLoader`.
2. **Chunking:** Splits text into 1000-character chunks with a 200-character overlap for context preservation.
3. **Embedding:** Converts chunks into mathematical vectors using `gemini-embedding-001` and stores them locally in a ChromaDB vector database.
4. **Retrieval & Generation:** Matches user queries to the most relevant chunks and passes the context to `gemini-3.6-flash` to generate a hallucination-free answer.

##  Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/rag_microproject.git](https://github.com/your-username/rag_microproject.git)
   cd rag_microproject



   Create a virtual environment:

Bash
python -m venv venv
venv\Scripts\activate
Install dependencies:

Bash
pip install -r requirements.txt
Set up your API Key:
Create a .env file in the root directory and add your Google Gemini API key:

Plaintext
GOOGLE_API_KEY="your_api_key_here"
**Usage**
Run the Streamlit application:

Bash
streamlit run app.py
Upload a PDF in the sidebar and start asking questions!

**Author**
Prithviraj Sharma

B.E. Artificial Intelligence & Machine Learning