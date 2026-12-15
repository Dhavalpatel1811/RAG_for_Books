from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOK_PATH = ROOT / "data" / "The Adventures of Sherlock Holmes.txt"
ARTIFACTS = ROOT / "artifacts"
CHUNKS_PATH = ARTIFACTS / "chunks.json"
EMB_PATH = ARTIFACTS / "embeddings.npy"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Embeddings
EMBED_MODEL = "all-MiniLM-L6-v2"

# Retrieval: semantic top-k + keyword (BM25) extras
TOP_K = 10
N_KEYWORD = 3

# LLM
LLM_MODEL = "gpt-4o-mini"
TEMPERATURE = 0
MAX_TOKENS = 300

REFUSAL = "This information is not available in the Book."

# Prompt v3
SYSTEM_PROMPT = f"""You are a RAG based question answering assistant.
Use the provided context only to answer the user's question.
Do not create the answer from your own knowledge.
After each fact in your answer, cite the chunk it came from, For Example 'Answer.......[Chunk 1]' & if there are multiple facts, cite each one separately.
If the answer is not contained within the context, say '{REFUSAL}'
Answer only what was asked, in one or two sentences. Do not add any additional information."""

USER_TEMPLATE = """Chunks:
{context}

Question: {question}"""

# API limits
RATE_LIMIT = "10/day"     # per user (IP address)
DAILY_CAP = 200           # all users together