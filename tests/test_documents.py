from documents.processor import extract_text
from retrieval.index import chunk_text


def test_txt_extraction():
    assert extract_text("sample.txt", b"Hello\nworld") == "Hello\nworld"


def test_chunking_overlap_and_limit():
    chunks = chunk_text("abcdefghij", chunk_size=6, overlap=2)
    assert len(chunks) >= 2
    assert chunks[0] == "abcdef"

