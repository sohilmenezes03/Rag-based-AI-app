# Hybrid RAG-Based AI Document Assistant

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about local .txt and .pdf documents.

The application combines keyword-based retrieval, semantic search, ensemble retrieval, cross-encoder reranking, and Google Gemini to generate answers grounded in the provided documents.

## Demo

![RAG Application Demo](assets/rag-demo.png)

 ## Architecture

```text
                    ┌─────────────────┐
                    │  Local Documents │
                    │  TXT / PDF Files │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Document Loading │
                    │   + Chunking     │
                    └────────┬────────┘
                             │
                ┌────────────┴────────────┐
                ▼                         ▼
        ┌───────────────┐         ┌───────────────┐
        │     BM25      │         │     FAISS     │
        │ Keyword Search│         │ Semantic Search│
        └───────┬───────┘         └───────┬───────┘
                │                         │
                └────────────┬────────────┘
                             ▼
                    ┌─────────────────┐
                    │ Weighted Ensemble│
                    │    Retrieval     │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Cross-Encoder   │
                    │    Reranker     │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Relevance Filter│
                    │ + Source Context│
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Google Gemini   │
                    │ Answer Generation│
                    └────────┬────────┘
                             │
                             ▼
                    Answer + Source Chunks
```
## Features

- Supports `.txt` and `.pdf` documents.
- Splits documents into overlapping chunks.
- Uses BM25 for keyword-based retrieval.
- Uses FAISS with Sentence Transformers for semantic similarity search.
- Combines BM25 and FAISS using weighted ensemble retrieval.
- Uses a Cross-Encoder reranker to improve candidate ranking.
- Filters weakly relevant results before answer generation.
- Preserves useful context from the same source document.
- Generates grounded answers using Google Gemini.
- Displays retrieved source chunks and reranker scores.
- Includes a retrieval evaluation script and question dataset.
- Runs locally or in Docker.

## Retrieval Pipeline

The application uses a multi-stage retrieval pipeline:

```text
User Query
    │
    ▼
┌─────────────────────────────┐
│      Hybrid Retrieval       │
│                             │
│  BM25 + FAISS Semantic      │
│        Retrieval            │
└──────────────┬──────────────┘
               │
               ▼
      Weighted Ensemble
               │
               ▼
     Top Candidate Chunks
               │
               ▼
    Cross-Encoder Reranking
               │
               ▼
      Relevance Filtering
               │
               ▼
Same-Document Context Preservation
               │
               ▼
       Relevant Context
               │
               ▼
       Google Gemini
               │
               ▼
Final Answer with Source Attribution
```

### Why Multiple Retrievers?

BM25 is useful for exact keyword matching.

FAISS performs semantic search using vector embeddings, allowing the system to find documents with similar meaning even when the exact words differ.

The two retrieval methods are combined using a weighted ensemble:

BM25 Weight: 0.3
FAISS Weight: 0.7
Reranking

After the ensemble retrieval stage, the candidate chunks are passed to a Cross-Encoder:

cross-encoder/ms-marco-MiniLM-L-6-v2

The reranker evaluates the relationship between the user query and each retrieved chunk and produces a more refined ranking.

The system also applies relevance filtering while allowing useful additional chunks from the same source document to be preserved as context.

## Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python |
| **Frontend / UI** | Streamlit |
| **LLM** | Google Gemini |
| **Embeddings** | Sentence Transformers |
| **Vector Search** | FAISS |
| **Keyword Retrieval** | BM25 |
| **Reranking** | Cross-Encoder |
| **Document Processing** | PyPDF |
| **Numerical Computing** | NumPy |

## Project Structure

```text
first-rag-based-agentic-ai/
│
├── main.py
├── evaluate.py
├── eval_dataset.json
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── requirements.txt
├── README.md
├── .env
├── docs/
│   ├── sample_rental_agreement.txt
│   ├── sample_nda.txt
│   └── ...
└── venv/
```

`.env` and `venv/` should not be pushed to GitHub.

## Setup

1. **Open a terminal in the project root.**

2. **Create and activate a virtual environment:**

```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
```

3. **Install dependencies:**

```powershell
   pip install -r requirements.txt
```

4. **Configure environment variables:**

   Copy `.env.example` to `.env` and add your Google API key.

```text
   GOOGLE_API_KEY=your_google_api_key
```

5. **Add documents:**

   Place `.txt` or `.pdf` files inside the `docs/` folder.

## Run

```powershell
streamlit run main.py
```

## Run with Docker

1. Copy `.env.example` to `.env` and add your Google API key.
2. Build and start the app:

```powershell
docker compose up --build
```

3. Open http://localhost:8501.

The first build takes a while because it installs PyTorch and downloads both models. The local `docs/` folder is mounted into the container. After changing documents, run `docker compose restart`.

To run the evaluation inside the container:

```powershell
docker compose run --rm rag-app python evaluate.py
```

## Evaluation

`evaluate.py` measures retrieval quality on the questions in `eval_dataset.json`. It does not call Gemini, so no API key is needed.

| Category | Questions | What it tests |
|---|---|---|
| `direct` | 32 | Wording close to the document |
| `paraphrase` | 23 | Same meaning in different words |
| `multi_document` | 6 | Answers that need two documents |
| `unanswerable` | 10 | Questions the documents do not answer |

```powershell
python evaluate.py
python evaluate.py --verbose
python evaluate.py --output results.json
```

Metrics are reported before and after reranking:

- **Hit@1 / Hit@k:** an expected document is ranked first / appears anywhere in the results. Hybrid retrieval returns up to 5 chunks and the reranker up to 3.
- **MRR:** mean reciprocal rank of the first expected document.
- **SrcRec:** share of expected documents retrieved.
- **EvidRec:** share of expected evidence passages found in the retrieved chunks.
- **Pass:** all expected documents and evidence passages were retrieved.

Unanswerable questions are reported separately as the number of chunks still returned for them.

> **Note:** The dataset is manually written for the five sample documents. It measures retrieval only, not the quality of generated answers.

## Future Improvements

- Answer-level evaluation
- Support for additional document formats
- Persistent vector storage
- Conversation memory
- Hybrid retrieval tuning
- Deployment to a cloud platform

## Key Learning Outcomes

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation
- Hybrid search
- Dense vector retrieval
- Keyword-based retrieval
- FAISS indexing
- Ensemble retrieval
- Cross-Encoder reranking
Document chunking
Context selection
LLM-based answer generation
Retrieval evaluation
