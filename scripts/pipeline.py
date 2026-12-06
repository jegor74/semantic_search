import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))             # adds project's root directory to Python search path

from src.data_loader import clean_pages
from src.data_loader import load_text_files, load_pdf_pages
from src.data_loader import save_parsed_pages

from src.chunker import save_chunks_to_file, chunk_pages
from src.embedder import embed_passages
from src.indexer import create_index, save_index


raw_dir = Path("data/raw")                                     # defining the source directory

raw_pages = []                                                 # storing source records

for file in sorted(raw_dir.glob("*.pdf")):
    pages = load_pdf_pages(file)
    raw_pages.extend(pages)

text_files = load_text_files(str(raw_dir))
for file_name, text in sorted(text_files.items()):
    source = {"source": file_name, "page": None, "text": text}
    raw_pages.append(source)



cleaned_pages = clean_pages(raw_pages)                         # cleaning pages in memory

if not cleaned_pages:
    raise RuntimeError(
        "No valid pages were loaded from data/raw directory."
    )

save_parsed_pages(cleaned_pages)
print("✅ Pages loaded, cleaned and saved.")


page_chunks = chunk_pages(cleaned_pages)                       # splitting pages into chunks
if not page_chunks:                                            # raising an exception if no chunks were created
    raise RuntimeError("No chunks were created from the cleaned pages.")
save_chunks_to_file(page_chunks)                               # saving chunks
print("✅ Page chunks created and saved.")

chunk_texts = [chunk["text"] for chunk in page_chunks]         # collecting texts for encoding

embeddings = embed_passages(chunk_texts, batch_size=32)        # encoding passages in batches

print(
    f"✅ Created {len(embeddings)} embeddings "
    f"with dimension {embeddings.shape[1]}."
)


index = create_index(embeddings)
save_index(index)
print("✅ Index created and saved.")
