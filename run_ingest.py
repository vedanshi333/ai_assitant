#!/usr/bin/env python3
"""
Improved run_ingest.py wrapper for full ingest pipeline with metadata and overlap.
Usage: python assistant/run_ingest.py <pdf_path> [output_vectors.json]
"""
import sys
import os

# Add venv site-packages if needed (for standalone run)
assistant_dir = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != assistant_dir:
    os.chdir(assistant_dir)
    print(f"Changed to assistant dir: {os.getcwd()}")

# Assume run from activated venv or dependencies in sys.path
# No hardcoded venv_site

print("Importing ingest...")
import ingest  # from assistant/ingest.py
print("ingest imported successfully")

if len(sys.argv) < 2:
    print("Usage: python run_ingest.py <pdf_path> [out_vectors.json]")
    print("Example: python run_ingest.py docs/annual-report-2024-2025.pdf")
    sys.exit(1)

pdf_path = sys.argv[1]
out_path = sys.argv[2] if len(sys.argv) > 2 else 'vectors.json'

print(f"Ingesting {pdf_path} → {out_path}")

try:
    ingest.ingest(pdf_path, out_path)
    print(f"✅ SUCCESS: Ingested {pdf_path} to {out_path}")
except Exception as e:
    print(f"❌ ERROR: {e}", file=sys.stderr)
    sys.exit(1)

