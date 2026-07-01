#!/usr/bin/env python3
"""
Ragas Evaluation Script for RAG Assistant
This script evaluates the assistant's retrieval and answer generation using Ragas
and local Ollama models (llama3.2 and mxbai-embed-large).
"""

import os
import sys
import time
import json
import logging
from datasets import Dataset
from openai import OpenAI

# Set up logging to show progress clearly
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Verify we can import from RAG assistant modules
try:
    from retriever import load_vectors_with_vectorizer, top_k
    from utils import build_prompt, apply_response_filter
    from assistant import call_ollama
except ImportError as e:
    logger.error(f"Failed to import modules from RAG assistant: {e}")
    logger.error("Make sure to run this script from the assistant directory.")
    sys.exit(1)

# Ragas imports
try:
    from ragas import evaluate
    from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextRecall
    from ragas.llms import llm_factory
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.run_config import RunConfig
except ImportError as e:
    logger.error(f"Failed to import Ragas modules: {e}")
    logger.error("Ensure requirements are installed: pip install ragas langchain-ollama datasets")
    sys.exit(1)


# Define representative evaluation questions with ground truth reference answers
EVAL_QUESTIONS = [
    {
        "question": "When was TCS founded?",
        "ground_truth": "Tata Consultancy Services (TCS) was founded in 1968 as a division of Tata Sons."
    },
    {
        "question": "What was TCS' revenue in the fiscal year 2024-2025?",
        "ground_truth": "In the fiscal year 2024-2025, TCS achieved consolidated revenue of $29.1 billion, representing a growth of 6.8% in constant currency."
    },
    {
        "question": "What is the annual report of 2024-2025 about?",
        "ground_truth": "This document is the annual report of Tata Consultancy Services (TCS) for the fiscal year 2024-2025, detailing its financial performance, business operations, corporate governance, and strategy."
    }
]


def generate_evaluation_dataset():
    """Run the local RAG pipeline to generate inputs, retrieved contexts, and answers."""
    logger.info("Loading vector index...")
    try:
        texts, vecs, metadata_list, vectorizer_data = load_vectors_with_vectorizer('vectors.json')
    except Exception as e:
        logger.error(f"Failed to load vectors: {e}")
        logger.error("Please run the ingestion script first: python ingest.py docs/annual-report-2024-2025.pdf")
        sys.exit(1)

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    logger.info(f"Running pipeline for {len(EVAL_QUESTIONS)} evaluation queries...")
    for item in EVAL_QUESTIONS:
        q = item["question"]
        gt = item["ground_truth"]
        
        logger.info(f"Processing query: '{q}'")
        
        # 1. Retrieve passages using the MMR retriever
        passages = top_k(
            q, texts, vecs, metadata_list,
            k=8, vectorizer_data=vectorizer_data,
            use_mmr=True
        )
        context_list = [p for p, _ in passages]
        
        # 2. Build prompt
        prompt = build_prompt(q, context_list, [])
        
        # 3. Generate response using local Ollama model
        try:
            raw_response = call_ollama(prompt)
            # Apply hallucination filter
            answer = apply_response_filter(raw_response, context_list)
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            answer = "Failed to generate answer due to local model error."

        questions.append(q)
        answers.append(answer)
        contexts.append(context_list)
        ground_truths.append(gt)
        
        logger.info(f"Generated Answer: '{answer[:100]}...'")
        logger.info(f"Retrieved {len(context_list)} passages.")
        print("-" * 50)

    # Format into Hugging Face Dataset format
    dataset_dict = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    
    return Dataset.from_dict(dataset_dict)


def main():
    logger.info("=== Starting Ragas Evaluation ===")
    
    # 1. Generate the evaluation dataset
    dataset = generate_evaluation_dataset()
    
    # 2. Initialize local evaluator clients pointing to Ollama's OpenAI-compatible endpoint
    logger.info("Initializing local Ragas LLM and Embeddings wrappers...")
    try:
        # Ollama's API has built-in OpenAI compatability on port 11434
        client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
        
        # Using llm_factory and OpenAIEmbeddings for compatibility with Ragas 0.4
        evaluator_llm = llm_factory(model="llama3.2", client=client)
        evaluator_embeddings = OpenAIEmbeddings(model="mxbai-embed-large", client=client)
    except Exception as e:
        logger.error(f"Failed to initialize evaluation models: {e}")
        logger.error("Verify that Ollama is running and has llama3.2 and mxbai-embed-large models loaded.")
        sys.exit(1)

    # 3. Setup metrics with the local wrappers
    logger.info("Configuring evaluation metrics...")
    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        ContextRecall(llm=evaluator_llm)
    ]

    # 4. Run evaluation with run configuration optimized for local models (sequential worker, higher timeout)
    logger.info("Running Ragas evaluation metrics...")
    run_config = RunConfig(timeout=300, max_workers=1)
    
    start_time = time.time()
    try:
        results = evaluate(
            dataset=dataset,
            metrics=metrics,
            run_config=run_config
        )
        elapsed_time = time.time() - start_time
        logger.info(f"Evaluation completed in {elapsed_time:.2f} seconds.")
        
        # Print results
        print("\n" + "=" * 20 + " RAGAS EVALUATION RESULTS " + "=" * 20)
        print(results)
        print("=" * 66 + "\n")
        
        # Convert results to DataFrame and save to JSON
        df_results = results.to_pandas()
        results_file = "ragas_eval_results.json"
        df_results.to_json(results_file, orient="records", indent=4)
        logger.info(f"Detailed scores saved to {results_file}")
        
    except Exception as e:
        logger.error(f"Ragas evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
