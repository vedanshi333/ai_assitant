import os
import sys

# Change to script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

print(f"Working directory: {os.getcwd()}")
print(f"Files: {os.listdir('.')}")

pdf_path = 'docs/annual-report-2024-2025.pdf'
print(f"PDF exists: {os.path.exists(pdf_path)}")

# Try importing
try:
    import pdfplumber
    print("pdfplumber imported successfully")
    
    with pdfplumber.open(pdf_path) as pdf:
        print(f"Pages: {len(pdf.pages)}")
        text = pdf.pages[0].extract_text()[:100]
        print(f"First page text: {text}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

