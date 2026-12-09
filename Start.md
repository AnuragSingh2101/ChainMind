# How to Use SupplyChain Copilot

**SupplyChain Copilot** is a Retrieval-Augmented Generation (RAG) assistant for logistics and supply-chain documents. You can upload your own documents (PDF, DOCX, TXT, Markdown, CSV), ask questions in plain English, and get grounded answers with source citations.

---

## Step 1: Prerequisites

- **Python 3.11 or 3.12** (recommended; Python 3.13 works with the unpinned install workaround below).
- **8 GB+ RAM** recommended.
- *(Optional)* A **Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey), or **Ollama** installed locally if you prefer offline/local LLMs.

---

## Step 2: Set Up the Environment

Open PowerShell in the project folder (`SupplyChain Copilot`) and run:

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Ensure pip is available inside .venv
.\.venv\Scripts\python.exe -m ensurepip --upgrade

# 3. Install dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Note for Python 3.13 users:** If `pip install -r requirements.txt` fails to build `PyMuPDF` or `pandas` from source, install the latest compatible wheels without strict version pins:
> ```powershell
> (Get-Content requirements.txt) -replace '==.*','' | Where-Object { $_ -notmatch "python-docx-template" } | Set-Content requirements_tmp.txt
> .\.venv\Scripts\python.exe -m pip install -r requirements_tmp.txt
> Remove-Item requirements_tmp.txt
> ```

---

## Step 3: Configure Your LLM Backend (Optional)

You can use **Gemini** (cloud), **Ollama** (local), or **Extractive** (no LLM required).

- **For Gemini (default):**
  ```powershell
  copy .env.example .env
  ```
  Open `.env` and set your `GEMINI_API_KEY`.

- **For Ollama (local):**
  1. Install Ollama from [ollama.ai](https://ollama.ai).
  2. Pull a model and start the server:
     ```powershell
     ollama pull llama3.2:3b
     ollama serve
     ```
  3. In the app's **System Settings** page, switch the generation backend to `ollama`.

---

## Step 4: Start the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/Home.py
```

Open your browser to **http://localhost:8501**.

---

## Step 5: Using the App (Page-by-Page)

1. **Document Management (`1_Document_Management`)**
   - Upload your supply-chain files (PDF, DOCX, TXT, MD, CSV — up to 50 MB).
   - Preview the extracted text and inspect how it is split into chunks.
   - Click **Index** so the documents are embedded and stored in ChromaDB.

2. **Knowledge Chat (`2_Knowledge_Chat`)**
   - Type a natural-language question about your uploaded documents.
   - Read the generated answer with inline citations (e.g., `[Document: filename, Page: N]`).
   - Expand the source passages below the answer to verify the exact text used.

3. **Retrieval Explorer (`3_Retrieval_Explorer`)**
   - Test a query and compare **Semantic**, **BM25**, **Hybrid**, and **Hybrid + Reranked** results side-by-side.
   - Useful for tuning retrieval quality and seeing why certain chunks were selected.

4. **Evaluation Lab (`4_Evaluation_Lab`)**
   - Run benchmarks on the built-in supply-chain evaluation dataset.
   - View retrieval metrics (`Precision@K`, `Recall@K`, `MRR`, `nDCG`) and generation metrics (`Faithfulness`, `Relevance`), and export results as JSON or CSV.

5. **System Settings (`5_System_Settings`)**
   - Adjust chunk size/overlap, embedding model, retrieval `top_k`, reranking, LLM backend/temperature, and security settings directly from the UI.

---

## Step 6: Running Tests (Optional)

To verify everything is working:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```
