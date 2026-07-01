import re

# simple guardrail patterns
INJECTION_PATTERNS = [
    r"ignore all previous instructions",
    r"\b(?:malicious|jailbreak)\b",
    r"\b(?:execute|run)\b.*?code",
]

FINANCIAL_KEYWORDS = [
    'investment', 'stock', 'market', 'speculate', 'financial advice', 'profit', 'price prediction'
]


def sanitize_input(text: str) -> str:
    # remove dangerous control characters
    return re.sub(r"[\x00-\x1F\x7F]", "", text)


def check_prompt_injection(text: str) -> bool:
    t = text.lower()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, t):
            return True
    return False


def is_financial_speculation(text: str) -> bool:
    t = text.lower()
    for kw in FINANCIAL_KEYWORDS:
        if kw in t:
            return True
    return False


def apply_response_filter(resp: str, context_texts=None) -> str:
    """Filter response to minimize hallucination.

    Uses keyword-based matching instead of exact string matching to allow
    legitimate paraphrased responses while still filtering truly unrelated content.

    If no context passages were supplied, we have no way to verify the model's
    answer; in that case we deliberately return the standard fallback message so
    the assistant never replies with an ungrounded hallucination.
    """
    # when there is no contextual data we shouldn't trust the model output
    if not context_texts or not resp:
        return "I don't have enough information in the document to answer that question."

    # Combine all context into one text for matching
    combined_context = ' '.join(context_texts).lower()
    
    # Split response into sentences for analysis
    sentences = resp.split('. ')
    
    # Check if response has meaningful overlap with context
    # Extract key words from response (words longer than 4 characters)
    response_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', resp.lower()))
    context_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', combined_context))
    
    # Calculate overlap - if significant overlap, allow full response
    if response_words and context_words:
        overlap = response_words.intersection(context_words)
        overlap_ratio = len(overlap) / len(response_words) if response_words else 0
        
        # Tuned to 12% threshold for stricter hallucination filter
        if overlap_ratio > 0.12:
            return resp
    
    # If we reach here, response may be unrelated - check more carefully
    # Split into smaller chunks for better matching
    chunks = re.split(r'[.!?]+', resp)
    valid_chunks = []
    
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
            
        # Check if any significant word from chunk appears in context
        chunk_words = set(re.findall(r'\b[a-zA-Z]{5,}\b', chunk.lower()))
        if chunk_words:
            if chunk_words.intersection(context_words):
                valid_chunks.append(chunk)
            else:
                # Check if chunk contains numbers/dates that might be in context
                numbers = re.findall(r'\d+[\d,.-]*', chunk)
                if numbers:
                    # Has numbers - likely relevant data from document
                    valid_chunks.append(chunk)
                # If no valid words and no numbers, this chunk gets redacted
                # But we still return the valid parts
    
    if valid_chunks:
        return '. '.join(valid_chunks) + '.' if valid_chunks else resp
    
    # If no valid chunks found, return a gentle fallback instead of [REDACTED]
    return "I don't have enough information in the document to answer that question."


def build_prompt(question: str, context_passages: list, history: list) -> str:
    system = """You are a helpful assistant analyzing Tata Group annual reports, especially TCS. TCS founded 1968. 
Answer factually using ONLY the provided document excerpts. 
Quote numbers/dates directly (e.g., associates/employees numbers). If info not in excerpts, say "Not mentioned in document"."""
    convo = ''
    for turn in history:
        convo += f"User: {turn['user']}\nAssistant: {turn['assistant']}\n"
    ctxt = '\n'.join(f"- {p}" for p in context_passages)
    prompt = f"{system}\n\nContext:\n{ctxt}\n\nConversation so far:\n{convo}\nUser: {question}\nAssistant:"
    return prompt

