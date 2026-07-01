import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


def load_vectors(path='vectors.json'):
    """Load vectors and text from JSON file.
    
    Returns:
        tuple: (texts, vecs) - backwards compatible
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle both old format (list) and new format (dict with 'data' key)
    if isinstance(data, list):
        items = data
    else:
        items = data.get('data', [])
    
    texts = [item['text'] for item in items]
    vecs = np.array([item['embedding'] for item in items])
    
    # Return only 2 values for backwards compatible
    return texts, vecs


def load_vectors_with_vectorizer(path='vectors.json'):
    """Load vectors, text, metadata, and vectorizer data from JSON file.
    
    Returns:
        tuple: (texts, vecs, metadata_list, vectorizer_data)
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle both old format (list) and new format (dict with 'data' key)
    if isinstance(data, list):
        items = data
        metadata_list = None
    else:
        items = data.get('data', [])
        metadata_list = [item.get('metadata', {}) for item in items]
    
    texts = [item['text'] for item in items]
    vecs = np.array([item['embedding'] for item in items])
    
    # Also load vectorizer data if available
    vectorizer_data = data.get('vectorizer', None) if isinstance(data, dict) else None
    
    return texts, vecs, metadata_list, vectorizer_data


def create_vectorizer_from_stored(vectorizer_data):
    """Recreate a TfidfVectorizer from stored vocabulary and IDF."""
    if not vectorizer_data:
        return None
    
    try:
        vocabulary = vectorizer_data.get('vocabulary', {})
        idf = vectorizer_data.get('idf', [])
        
        if not vocabulary or not idf:
            return None
        
        # Create a new vectorizer and set its parameters
        vectorizer = TfidfVectorizer(vocabulary=vocabulary)
        # Set the idf_ manually (it's normally read-only)
        vectorizer._idf = np.array(idf)
        
        return vectorizer
    except Exception as e:
        print(f"Error creating vectorizer from stored data: {e}")
        return None


def embed_query(query, texts=None, vecs=None, vectorizer_data=None):
    """Embed query using the stored vectorizer vocabulary.
    
    This ensures query embedding uses the same vocabulary as the stored document vectors.
    """
    # First try to use stored vectorizer
    if vectorizer_data:
        try:
            vectorizer = create_vectorizer_from_stored(vectorizer_data)
            if vectorizer:
                query_vec = vectorizer.transform([query]).toarray()
                return query_vec[0]
        except Exception as e:
            print(f"Error using stored vectorizer: {e}")
    
    # Fallback: fit a new vectorizer on texts if available
    if texts is not None and vecs is not None and len(texts) > 0:
        try:
            # Get vector dimension from stored vectors
            vec_size = vecs.shape[1] if len(vecs.shape) > 1 else 0
            if vec_size > 0:
                # Fit TF-IDF on all texts to get consistent vocabulary
                vectorizer = TfidfVectorizer(max_features=min(vec_size, 10000))
                # Fit on texts to get vocabulary
                vectorizer.fit_transform(texts)
                # Transform query
                query_vec = vectorizer.transform([query]).toarray()
                
                # Pad or truncate to match stored vector size
                if query_vec.shape[1] < vec_size:
                    # Pad with zeros
                    padding = np.zeros((1, vec_size - query_vec.shape[1]))
                    query_vec = np.hstack([query_vec, padding])
                elif query_vec.shape[1] > vec_size:
                    # Truncate
                    query_vec = query_vec[:, :vec_size]
                    
                return query_vec[0]
        except Exception as e:
            print(f"Error in fallback embedding: {e}")
        
    # Fallback: return zeros if we can't embed properly
    if vecs is not None and len(vecs.shape) > 1:
        return np.zeros(vecs.shape[1])
    return np.array([])


def top_k(query, texts, vecs, metadata_list=None, k=8, vectorizer_data=None, use_mmr=True, diversity_lambda=0.15, min_sim=0.08, page_filter=None):
    """Find top-k most similar passages with optional MMR diversity and page filtering.
    
    Args:
        metadata_list: List of metadata dicts matching texts (from vectors.json)
        use_mmr: Use Maximal Marginal Relevance for result diversity
        diversity_lambda: MMR diversity weight (0=greedy, 1=max diversity). Optimized to 0.15 for relevance.
        page_filter: List of page numbers to filter (e.g., [1,5,10])
    """

    qv = embed_query(query, texts, vecs, vectorizer_data)
    
    if len(qv) == 0:
        return [(texts[i], 0.0) for i in range(min(k, len(texts)))]
    
    sims = cosine_similarity([qv], vecs)[0]
    
    # Apply page filtering first
    valid_indices = list(range(len(texts)))
    if page_filter and metadata_list:
        valid_indices = []
        for i, meta in enumerate(metadata_list):
            if meta and meta.get('pages', []) and any(p in page_filter for p in meta['pages']):
                valid_indices.append(i)
    
    sims_filtered = sims[valid_indices] if valid_indices != list(range(len(texts))) else sims
    texts_filtered = [texts[i] for i in valid_indices]
    
    # Apply min_sim filter early for efficiency
    mask = sims_filtered >= min_sim
    sims_filtered = sims_filtered[mask]
    texts_filtered = [texts_filtered[i] for i, keep in enumerate(mask) if keep]
    
    if len(sims_filtered) == 0:
        return []
    
    # Standard top-k
    if not use_mmr:
        idx = np.argsort(sims_filtered)[::-1][:k]
        return [(texts_filtered[i], float(sims_filtered[i])) for i in idx]
    
# MMR algorithm for diversity - FIXED: skip TF-IDF on short texts, use simple overlap
    selected = []
    indices = list(range(len(sims_filtered)))
    
    first_idx = np.argmax(sims_filtered)
    selected.append((texts_filtered[first_idx], float(sims_filtered[first_idx])))
    indices.remove(first_idx)
    
    for _ in range(1, min(k, len(sims_filtered))):
        if not indices:
            break
        
        max_score = -1
        best_idx = -1
        
        for idx in indices[:]:
            sim_query = sims_filtered[idx]
            sim_diversity = 0
            
            for sel_text, _ in selected:
                if len(sel_text) < 50 or len(texts_filtered[idx]) < 50:
                    # Skip TF-IDF for very short texts - use simple word overlap
                    sel_words = set(sel_text.lower().split()) - {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'who', 'boy', 'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use'}
                    idx_words = set(texts_filtered[idx].lower().split()) - {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'who', 'boy', 'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use'}
                    sim_sel = len(sel_words & idx_words) / max(len(sel_words), len(idx_words), 1)
                else:
                    try:
                        sim_sel = cosine_similarity(
                            [TfidfVectorizer(min_df=1, max_features=100).fit_transform([sel_text]).toarray()[0]],
                            [TfidfVectorizer(min_df=1, max_features=100).fit_transform([texts_filtered[idx]]).toarray()[0]]
                        )[0][0]
                    except:
                        sim_sel = 0.0
                
                sim_diversity = max(sim_diversity, sim_sel)
            
            score = diversity_lambda * sim_query + (1 - diversity_lambda) * (1 - sim_diversity)
            if score > max_score:
                max_score = score
                best_idx = idx
        
        if best_idx >= 0 and best_idx < len(texts_filtered):
            selected.append((texts_filtered[best_idx], float(sims_filtered[best_idx])))
            indices.remove(best_idx)
    
    return selected


# Backwards compatibility - old function signatures
def load_vectors_legacy(path='vectors.json'):
    """Legacy function that returns (texts, vecs) tuple."""
    texts, vecs, _ = load_vectors(path)
    return texts, vecs


# For backwards compatibility - update the module to use new function
load_vectors_original = load_vectors

