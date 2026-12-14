import json
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from src import config


def build_index():
    text = config.BOOK_PATH.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_text(text)

    model = SentenceTransformer(config.EMBED_MODEL)
    embeddings = model.encode(chunks, normalize_embeddings=True, show_progress_bar=True)

    config.ARTIFACTS.mkdir(exist_ok=True)
    config.CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(config.EMB_PATH, embeddings)
    print(f"Saved {len(chunks)} chunks, embeddings {embeddings.shape}")


if __name__ == "__main__":
    build_index()