from io import BytesIO
from pathlib import Path

import fitz
import pandas as pd
from docx import Document

from core.exceptions import DocumentProcessingError


def extract_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".pdf":
            text = []
            with fitz.open(stream=content, filetype="pdf") as pdf:
                for page in pdf:
                    text.append(page.get_text())
            return "\n".join(text).strip()
        if suffix == ".docx":
            document = Document(BytesIO(content))
            return "\n".join(
                paragraph.text for paragraph in document.paragraphs
                if paragraph.text.strip()
            ).strip()
        if suffix == ".txt":
            return content.decode("utf-8-sig").strip()
        if suffix == ".csv":
            frame = pd.read_csv(BytesIO(content))
            return frame.to_csv(index=False).strip()
        raise DocumentProcessingError(f"Unsupported file type: {suffix}")
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError(f"Could not extract {filename}: {exc}") from exc


def process_uploads(uploaded_files: list[tuple[str, bytes]]) -> list[dict[str, str]]:
    documents = []
    for filename, content in uploaded_files:
        documents.append({
            "filename": filename,
            "text": extract_text(filename, content),
        })
    return documents
