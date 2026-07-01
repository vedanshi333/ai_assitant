import json
from retriever import load_vectors_with_vectorizer, top_k

texts, vecs, metadata_list, vectorizer_data = load_vectors_with_vectorizer('c:/Users/maule/Downloads/RAG/assistant/vectors.json')
for query in ["what is the document about?", "annual report summary", "what is TCS about?"]:
    print("\n=== query:", query)
    passages = top_k(query, texts, vecs, k=5, vectorizer_data=vectorizer_data)
    for p, score in passages:
        print(score, p[:200].replace("\n"," "))
