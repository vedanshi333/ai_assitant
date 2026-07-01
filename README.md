# Conversational Document Assistant (Ollama) - TCS RAG Edition

This project sets up a conversational RAG AI for Tata Consultancy Services (TCS) annual reports using Ollama LLM, TF-IDF retrieval with MMR reranking, and guardrails.

Tested end-to-end with llama3.2, 2023 chunks from TCS PDF.

## Features
- PDF ingestion → vector index (vectors.json)
- Retrieval: cosine sim + MMR diversity
- Multi-turn chat with history
- Guardrails: injection/financial speculation block, response filtering
- Local: no API keys

## Quick Start (Windows)
1. **Ollama**: Download/install, `ollama pull llama3.2`, `ollama serve`
2. **Venv**: `cd assistant`, `python -m venv venv`, `venv\\Scripts\\activate`, `pip install -r requirements.txt`
3. **Ingest TCS PDF**:
   ```
   python ingest.py ../docs/tcs-annual-report.pdf
   ```
   → vectors.json generated
4. **Backend**: `python assistant.py` (port 3000)
5. **Health**: `curl http://localhost:3000/health` → `{"status":"ok","chunks":2023}`
6. **Chat**:
   - Browser: http://localhost:3000/chat
   - POST: `curl.exe -X POST http://localhost:3000/chat -H "Content-Type: application/json" -d @test_post.json`
   - Query ex: "What is TCS revenue?"

Reset: POST /reset

## Evaluation with Ragas

The assistant includes a Ragas evaluation pipeline to systematically score retrieval quality and response generation capabilities using local LLM and embedding models.

### Prerequisites for Evaluation
1. Pull the embedding model from Ollama:
   ```bash
   ollama pull mxbai-embed-large
   ```
2. The evaluation script uses `llama3.2` (for the LLM judge) and `mxbai-embed-large` (for vector embeddings similarity). Ensure both models are pulled and Ollama is running (`ollama serve`).

### Running the Evaluation
To evaluate the assistant's performance on standard RAG metrics (Faithfulness, Answer Relevancy, and Context Recall):
```bash
python eval_ragas.py
```

This will:
- Process a test set of questions (TCS founding, revenue, and report summary) through the RAG pipeline.
- Evaluate the responses using local Ollama model instances.
- Save detailed individual results to [ragas_eval_results.json](file:///c:/Users/maule/Downloads/RAG/assistant/ragas_eval_results.json).

## Files
- `assistant.py`: Flask /chat (GET=UI, POST=query)
- `ingest.py`: PDF chunk → TF-IDF
- `retriever.py`: Search + MMR (lambda=0.15, min_sim=0.08)
- `utils.py`: Prompts, guards
- `eval_ragas.py`: Standalone evaluation script using Ragas and local Ollama models
- `frontend/chat.html`: UI
- `vectors.json`: Index
- `ragas_eval_results.json`: Saved evaluation results and scores

## Notes
- Ollama CLI positional prompt (no --prompt flag).
- Optimized for TCS financials, hallucination tuned.
- Run configurations are optimized for local models (`max_workers=1` in evaluation to prevent local system/Ollama overload).

RAG Assistant complete and live!
