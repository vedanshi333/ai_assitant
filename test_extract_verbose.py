import importlib.util
from pathlib import Path
import logging

# load ingest module without importing whole package
spec = importlib.util.spec_from_file_location("ingest", Path(__file__).parent / "ingest.py")
ingest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingest)

# force debug logging to file
logfile = Path(__file__).parent / "extract_debug.log"
logging.basicConfig(level=logging.DEBUG, filename=str(logfile), filemode="w", format="%(levelname)s:%(message)s")
logging.getLogger().setLevel(logging.DEBUG)

path = r"c:\Users\maule\Downloads\RAG\assistant\docs\annual-report-2024-2025.pdf"
print("extracting from", path)
text = ingest.extract_text_from_pdf(path)
print("extracted length", len(text))
print("sample text:\n", text[:1000])

chunks = ingest.split_text(text)
print("num chunks", len(chunks))
print("first chunk sample:\n", chunks[0])

# also dump logfile content at end
with open(logfile, 'r', encoding='utf-8') as f:
    print("\n--- log file ---\n")
    print(f.read())
