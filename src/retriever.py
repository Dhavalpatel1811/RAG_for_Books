import json
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from src import config


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self):
        self.chunks = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
        self.embeddings = np.load(config.EMB_PATH)
        self.model = SentenceTransformer(config.EMBED_MODEL)
        self.bm25 = BM25Okapi([tokenize(c) for c in self.chunks])

    def retrieve(self, question, top_k=config.TOP_K, n_keyword=config.N_KEYWORD):
        q = self.model.encode(question, normalize_embeddings=True)
        scores = self.embeddings @ q  # cosine similarity (vectors are normalized)
        semantic = np.argsort(-scores, kind="stable")[:top_k].tolist()

        kw_scores = self.bm25.get_scores(tokenize(question))
        keyword = np.argsort(-kw_scores, kind="stable")[:n_keyword].tolist()

        picked = semantic + [i for i in keyword if i not in semantic]
        return [(i, float(scores[i])) for i in picked]