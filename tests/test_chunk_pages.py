from src.chunker import chunk_pages
from src.data_loader import clean_pages
from unittest.mock import patch


def test_chunk_pages_preserves_metadata():
    """
    Preserves chunk metadata and numbering while skipping empty pages.
    """

    pages = [
        {"source": "sample.pdf", "page": 1, "text": "First page."},
        {"source": "sample.pdf", "page": 2, "text": " \n\t "},
        {"source": "sample.pdf", "page": 3, "text": "Third page."}
    ]

    side_effect = [
        ["First fragment.", "Second fragment.", "Third fragment."],
        ["Fourth fragment.", "Fifth fragment."]
    ]
    
    with patch("src.chunker.split_text_by_sentences", side_effect=side_effect):
        result = chunk_pages(pages, 200, 50)

    assert len(result) == 5
    assert [record["page"] for record in result] == [1, 1, 1, 3, 3]


def test_clean_and_chunk_mixed_records():
    """
    Preserves metadata when cleaning and chunking mixed PDF and TXT records.
    """

    pages = [
        {"source": "sample.pdf", "page": 1, "text": "First page."},
        {"source": "sample.pdf", "page": 2, "text": " \n\t "},
        {"source": "sample.txt", "page": None, "text": "Page from txt."}
    ]
    
    cleaned_pages = clean_pages(pages)
    chunks = chunk_pages(cleaned_pages)

    assert len(chunks) == 2
    assert [record["page"] for record in chunks] == [1, None]
    assert [record["source"] for record in chunks] == ["sample.pdf", "sample.txt"]
    assert [record["text"] for record in chunks] == ["First page.", "Page from txt."]
    assert [record["chunk_id"] for record in chunks] == [0, 0]




