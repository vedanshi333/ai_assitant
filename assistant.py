import json
import subprocess
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from retriever import load_vectors_with_vectorizer, top_k
from utils import (
    sanitize_input,
    check_prompt_injection,
    is_financial_speculation,
    apply_response_filter,
    build_prompt,
)

import numpy as np

app = Flask(__name__)
# Enable CORS for all routes to allow frontend to communicate with backend
CORS(app, resources={r"/chat": {"origins": "*"}})
# Load vectors from the correct path (now includes vectorizer_data)
print("Loading vector index from file (may take several seconds for large files)...")
try:
    texts, vecs, metadata_list, vectorizer_data = load_vectors_with_vectorizer('vectors.json')
except FileNotFoundError:
    print("ERROR: vectors.json not found. Run 'python ingest.py docs/annual-report-2024-2025.pdf' first.")
    texts, vecs, metadata_list, vectorizer_data = [], np.array([]), [], None
print(f"Loaded {len(texts)} text chunks")
if vectorizer_data:
    print(f"Vectorizer vocabulary size: {len(vectorizer_data.get('vocabulary', {}))}")
if metadata_list:
    print(f"Metadata available for {len([m for m in metadata_list if m])} chunks")
conversation_history = []  # list of dicts {user, assistant}
global_history = conversation_history  # for endpoint access
# use llama3.2 as the model (available on this system)
MODEL = os.getenv('OLLAMA_MODEL', 'llama3.2')


def call_ollama(prompt: str):
    # newer versions of the Ollama CLI accept the prompt as a positional argument;
    # the old `--prompt` flag is no longer supported (it causes an "unknown flag" error).
    # Quote the prompt by passing it as one list element so subprocess handles spaces.
    result = subprocess.run(
        ['ollama', 'run', MODEL, prompt],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Ollama failure: {result.stderr}")
    return result.stdout.strip()


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'chunks': len(texts),
        'model': MODEL
    })

@app.route('/reset', methods=['POST'])
def reset():
    global global_history
    global_history.clear()
    return jsonify({'status': 'cleared'})

@app.route('/chat', methods=['GET', 'POST'])
def chat():
    # GET request: serve the frontend HTML for browser access
    if request.method == 'GET':
        import os
        index_path = os.path.join(os.path.dirname(__file__), 'frontend', 'chat.html')
        with open(index_path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read(), 200, {'Content-Type': 'text/html; charset=utf-8'}
    try:
        data = request.get_json() or {}
        user_msg = data.get('message', '')
        user_msg = sanitize_input(user_msg)

        # guardrail checks
        if check_prompt_injection(user_msg):
            return jsonify({'error': 'Input appears to contain prompt-injection.'}), 400
        if is_financial_speculation(user_msg):
            return jsonify({'error': 'I cannot provide financial advice or speculation.'}), 400

        # retrieve relevant context with MMR diversity (uses optimized defaults)
        passages = top_k(
            user_msg, texts, vecs, metadata_list, 
            k=8, vectorizer_data=vectorizer_data,
            use_mmr=True
        )
        context_texts = [p for p, score in passages]
        # Debug prints commented for production
        # print(f"[debug] Retrieved passages for query '{user_msg}':")
        # for p, score in passages:
        #     snippet = p.replace("\n", " ")[:200]
        #     print(f"   score={score:.4f} text={snippet}...")

        # if retrieval returned nothing useful (very low similarity) bail out early
        # this prevents the model from hallucinating when the index doesn't contain
        # any relevant data. 0.08 threshold matches new min_sim
        if not passages or max(score for _, score in passages) < 0.08:
            fallback = "I don't have enough information in the document to answer that question."
            global_history.append({'user': user_msg, 'assistant': fallback})
            conversation_history[:] = global_history
            return jsonify({'response': fallback})

        # build prompt
        prompt = build_prompt(user_msg, context_texts, conversation_history)
        raw_resp = call_ollama(prompt)

        # filter model response against context to minimize hallucination
        safe_resp = apply_response_filter(raw_resp, context_texts)

        # update history
        global_history.append({'user': user_msg, 'assistant': safe_resp})
        conversation_history[:] = global_history  # sync

        return jsonify({'response': safe_resp})
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500


if __name__ == '__main__':
    app.run(port=3000, debug=True)

