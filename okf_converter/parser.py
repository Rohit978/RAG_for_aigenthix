import os
import sys
import subprocess
from pathlib import Path

# Ensure dependencies are available
try:
    import docx
except ImportError:
    print("[PARSER] python-docx not found. Installing...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "python-docx"], check=True)
        import docx
    except Exception as e:
        print(f"[PARSER] Failed to auto-install python-docx: {e}")
        raise e

try:
    import pypdf
except ImportError:
    print("[PARSER] pypdf not found. Installing...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "pypdf"], check=True)
        import pypdf
    except Exception as e:
        print(f"[PARSER] Failed to auto-install pypdf: {e}")
        raise e


def extract_txt(file_path: Path) -> str:
    """Reads a plain text or markdown file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_pdf(file_path: Path) -> str:
    """Extracts text page-by-page from a PDF."""
    reader = pypdf.PdfReader(str(file_path))
    pages_text = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            pages_text.append(f"--- Page {i+1} ---\n{text}")
    return "\n\n".join(pages_text)


def extract_docx(file_path: Path) -> str:
    """Extracts paragraphs and tables from a Word DOCX file."""
    doc = docx.Document(str(file_path))
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)
    
    # Extract text from tables
    for table in doc.tables:
        for row in table.rows:
            # cell texts could be repeated across merged cells, clean up duplicates in row
            row_text = []
            for cell in row.cells:
                text = cell.text.strip()
                if not row_text or row_text[-1] != text:
                    row_text.append(text)
            if any(row_text):
                full_text.append(" | ".join(row_text))
                
    return "\n".join(full_text)


def extract_text(file_path: Path) -> str:
    """Universal text extraction routing based on file extension."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
        
    suffix = file_path.suffix.lower()
    if suffix in (".txt", ".md", ".markdown"):
        return extract_txt(file_path)
    elif suffix == ".pdf":
        return extract_pdf(file_path)
    elif suffix == ".docx":
        return extract_docx(file_path)
    else:
        # Fallback to plain text for other file extensions
        try:
            return extract_txt(file_path)
        except Exception as e:
            raise ValueError(f"Unsupported file format: {suffix} (failed text fallback: {e})")
