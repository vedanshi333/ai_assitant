import importlib.util
from pathlib import Path

# load ingest module by file path to avoid importing full assistant package
spec = importlib.util.spec_from_file_location("ingest", Path(__file__).parent / "ingest.py")
ingest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingest)

path = r"c:\Users\maule\Downloads\RAG\annual-report-2024-2025.pdf"
print("calling extract_text_from_pdf on", path)
text = ingest.extract_text_from_pdf(path)
print("length:", len(text))
print(text[:1000])
