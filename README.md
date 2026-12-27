# FinBase Customer Support Assistant (RAG)
PDFs -> pdfplumber -> section-aware chunks (~900 chars, exact duplicates removed) -> BM25 + all-MiniLM-L6-v2 (fastembed, ONNX) -> rank fusion, top 5 -> Gemini -> cited answer.

```mermaid
flowchart LR
A[6 PDFs] --> B[Clean and chunk] --> C[BM25 + vector index]
U[React-free web UI] --> F[FastAPI] --> C --> L[Gemini] --> U
```
## Run
    pip install -r requirements.txt
    cp .env.example .env   # add your key and a current Gemini model name
    uvicorn app:app --reload
## Deploy (e.g. Render web service)
Build `pip install -r requirements.txt`; start `uvicorn app:app --host 0.0.0.0 --port $PORT`; set both variables.
## API
`POST /api/chat` with `{"question": "...", "history": []}` returns `answer`, `sources`, `grounded`. Docs at `/docs`.
## Design choices
In-memory NumPy index (under 1,000 chunks, rebuilt at start, so no database persistence issues). NOT_FOUND abstention, citations built from retrieved metadata.
## Evaluation
`python evaluate.py` reports Hit@5 and MRR. Answer correctness, groundedness and citation accuracy: check manually and record here.

| Setup | Hit@5 | MRR |
|---|---|---|
| BM25 only (10 questions) | 0.90 | 0.90 |
| BM25 + vectors (10 questions) | 0.90 | 0.90 |
