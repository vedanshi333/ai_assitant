import os
import json
import pdfplumber
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('smry', quiet=True)

CHUNK_SIZE = 1000  # characters
CHUNK_OVERLAP = 200  # characters overlap between chunks


def extract_text_from_pdf(pdf_path):
    """Extract text from PDF with multiple fallback strategies."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    logger.info(f"Opening PDF: {pdf_path}")
    full_text = ""
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            logger.info(f"PDF has {len(pdf.pages)} pages")
            
            for i, page in enumerate(pdf.pages):
                try:
                    # Try direct text extraction first
                    page_text = page.extract_text()
                    
                    if not page_text or not page_text.strip():
                        # Fallback: try extracting with layout preserved
                        page_text = page.extract_text(layout=True)
                    
                    if not page_text or not page_text.strip():
                        # Fallback: try extracting tables
                        tables = page.extract_tables()
                        if tables:
                            page_text = ""
                            for table in tables:
                                for row in table:
                                    if row:
                                        page_text += " | ".join(str(cell) if cell else "" for cell in row) + "\n"
                    
                    if page_text:
                        full_text += page_text + "\n"
                        logger.debug(f"Page {i+1}: extracted {len(page_text)} chars")
                    else:
                        logger.warning(f"Page {i+1}: No text extracted")
                        
                except Exception as e:
                    logger.error(f"Error extracting page {i+1}: {e}")
                    continue
            
    except Exception as e:
        logger.error(f"Error opening PDF: {e}")
        raise
    
    # Clean up the extracted text
    full_text = clean_text(full_text)
    logger.info(f"Total extracted text: {len(full_text)} characters")
    
    return full_text


def clean_text(text):
    """Clean and normalize extracted text."""
    if not text:
        return ""
    
    # Remove excessive whitespace
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        line = line.strip()
        if line:
            cleaned_lines.append(line)
    
    # Join with proper spacing
    text = ' '.join(cleaned_lines)
    
    # Remove multiple spaces
    import re
    text = re.sub(r'\s+', ' ', text)
    
    return text


def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks using recursive character splitting."""
    if not text or len(text.strip()) < size:
        logger.warning("Text too short for chunking")
        return [text.strip()]
    
    chunks = []
    start = 0
    
    while start < len(text):
        # Find natural break points (sentences, paragraphs)
        end = min(start + size, len(text))
        
        # Look for sentence end within overlap window
        if end < len(text):
            window = text[start:end + overlap]
            sent_end = window.rfind('. ') 
            if sent_end > size // 2:
                end = start + sent_end + 1
            elif '\n\n' in window:
                para_end = window.rfind('\n\n')
                if para_end > size // 2:
                    end = start + para_end + 2
        
        chunk = text[start:end].strip()
        if len(chunk) > 100:  # min chunk size
            chunks.append(chunk)
        
        start = max(end - overlap, 0)
    
    logger.info(f"Split into {len(chunks)} overlapping chunks (recursive)")
    return chunks


def embed_text(texts, vectorizer=None):
    """Generate TF-IDF embeddings for texts."""
    if not texts or len(texts) == 0:
        raise ValueError("No texts provided for embedding")
    
    # Use TF-IDF for embeddings
    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            max_features=10000,
            min_df=1,
            max_df=0.95,
            ngram_range=(1, 2)
        )
        embeddings = vectorizer.fit_transform(texts).toarray()
    else:
        embeddings = vectorizer.transform(texts).toarray()
    
    logger.info(f"Generated embeddings with shape: {embeddings.shape}")
    return embeddings, vectorizer


def ingest(pdf_path, out_path='vectors.json'):
    """Main function to ingest PDF and create vector store."""
    # Extract text from PDF
    text = extract_text_from_pdf(pdf_path)
    
    if not text or len(text) < 100:
        raise ValueError(f"Failed to extract sufficient text from PDF. Got {len(text)} chars")
    
    # Split into chunks
    chunks = split_text(text)
    
    if not chunks:
        raise ValueError("Failed to create any text chunks from PDF")
    
    logger.info(f"Created {len(chunks)} chunks")
    
    # also log a bit of the raw extracted text for sanity
    logger.debug(f"Raw extracted text sample: {text[:500]!r}")
    
    # Show sample of first chunk
    if chunks:
        logger.info(f"First chunk sample: {chunks[0][:200]}...")
    
    # Generate TF-IDF embeddings
    vectorizer = TfidfVectorizer(
        max_features=20000,
        min_df=1,
        max_df=0.95,
        ngram_range=(1, 3)
    )
    embeddings = vectorizer.fit_transform(chunks).toarray()

    # Create data entries
    data = []
    with pdfplumber.open(pdf_path) as pdf:
        page_texts = []
        for page_num, page in enumerate(pdf.pages):
            page_text = page.extract_text() or ''
            page_texts.append(page_text)
    
    # Removed unused vars
    for i, chunk in enumerate(chunks):
        # Simple page assignment - find which page contains most of chunk
        best_page = max(range(len(page_texts)), key=lambda p: sum(1 for word in chunk.split() if word in page_texts[p]), default=0)
        data.append({
            'id': i, 
            'text': chunk, 
            'embedding': embeddings[i].tolist(),
            'metadata': {'page': best_page + 1}
        })
        
        # Debug: log chunks with key terms
        if any(term in chunk.lower() for term in ['tcs', 'founded', '1968', 'associates', 'employees']):
            logger.info(f"Key chunk {i} (page {best_page+1}): {chunk[:150]}...")

    # Save vectorizer vocabulary for later use in query embedding
    vectorizer_data = {
        'vocabulary': vectorizer.vocabulary_,
        'idf': vectorizer.idf_.tolist(),
        'feature_names': vectorizer.get_feature_names_out().tolist()
    }

    # Save to file
    output_data = {
        'data': data, 
        'vectorizer': vectorizer_data,
        'metadata': {
            'source': pdf_path,
            'chunk_size': CHUNK_SIZE,
            'num_chunks': len(chunks)
        }
    }
    
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False)
    
    logger.info(f"Saved {len(chunks)} vectors to {out_path}")


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ingest.py path/to/file.pdf")
        sys.exit(1)
    ingest(sys.argv[1])

