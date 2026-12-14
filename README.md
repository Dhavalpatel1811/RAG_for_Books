# Sherlock Holmes RAG

A question answering system over *The Adventures of Sherlock Holmes* by Arthur Conan Doyle, built step by step to learn Retrieval-Augmented Generation (RAG): chunking, embeddings, hybrid retrieval, grounded generation with citations, and evaluation.

Ask a question about the book, and the system finds the relevant passages and answers **only from them**, citing the chunk each fact came from. If the book doesn't contain the answer, it says so instead of guessing.

```
Q: Where does Sherlock Holmes live?
A: Sherlock Holmes lives in lodgings in Baker Street. [Chunk 4]

Q: Who is Professor Moriarty?
A: This information is not available in the Book.
```

## Results

| Test set | Questions | Score |
|---|---|---|
| Tuning set (used to choose settings) | 10 | **9/10** |
| Fresh set (not used for tuning) | 5 | **5/5** |

Each set includes questions the book can't answer, to check that the model refuses instead of using outside knowledge.

Scores use an automatic key-word check, verified by hand where it was unclear. The sets are small, so treat them as a sanity check, not a benchmark.

## How it works

```
Book (.txt)
  -> split into chunks (1000 characters, 150 overlap)          ingest.py
  -> embed each chunk (all-MiniLM-L6-v2), save to disk
Question
  -> top 10 chunks by meaning (cosine similarity)               retriever.py
   + top 3 chunks by keywords (BM25), added if not already in
  -> LLM answers only from those chunks, with citations         generator.py
```

## Configuration

All settings live in `src/config.py`.

| Setting | Value | Why |
|---|---|---|
| Chunk size / overlap | 1000 / 150 characters | 200/20 lost context (who is speaking); 1000/150 keeps conversations together |
| Embedding model | `all-MiniLM-L6-v2` | `bge-small-en-v1.5` was mixed on my tests and about 2x slower |
| Semantic top-k | 10 | k=3 missed evidence ranked 6 to 10 |
| Keyword extras (BM25) | 3 | Catch questions that share rare words with the answer but not the meaning |
| LLM | `gpt-4o-mini`, temperature 0 | Stable answers, so changes in results come from changes in the system |
| Prompt | answer only from chunks, cite each fact, fixed refusal sentence, 1 to 2 sentences | A stricter "one chunk must state it" prompt caused wrong refusals |

## Experiments

Each change was tested on the same questions, one change at a time.

| Experiment | Result | Decision |
|---|---|---|
| Semantic top-3 | 7/10 | Baseline |
| Semantic top-10 | 8/10 | Keep: fixed a question with evidence at rank 9 |
| Stricter prompt (must quote one chunk) | 7/10 | Reject: more wrong refusals, did not fix retrieval misses |
| `bge-small-en-v1.5` embeddings | mixed (retrieval hit@10 6/8 vs 5/8, hit@3 3/8 vs 4/8) | Reject: no clear gain, slower |
| Hybrid with Reciprocal Rank Fusion | retrieval hit@10 6/8 | Reject: fusion pulled down a chunk ranked 2nd by keywords to 24th |
| Union (top-5 semantic + top-5 keyword) | 8/10 | Reject: dropped evidence at semantic rank 9 |
| **Semantic top-10 + 3 keyword extras** | **9/10, fresh 5/5** | **Keep** |

## Known limitations

- **Wording-sensitive retrieval.** "What name does the masked visitor give himself?" fails because the mask is described in a different chunk from the name. Rephrased versions of the question rank the evidence much higher.
- **Confident wrong answers.** When retrieval misses the evidence, the LLM sometimes answers from a chunk that looks similar instead of refusing.
- **Global questions** such as "summarise the book" are out of scope: retrieval only sees a small slice of the book.
- **Small test sets** (15 questions), so a difference of one question can be noise.

## Project structure

```
RAG/
├── data/                  book text (Project Gutenberg)
├── artifacts/             saved chunks and embeddings (created by ingest.py)
├── src/
│   ├── config.py          all settings and the prompt
│   ├── ingest.py          load, chunk, embed, save
│   ├── retriever.py       semantic + BM25 retrieval
│   ├── generator.py       prompt + OpenAI call
│   ├── rag.py             retrieve -> generate
│   ├── evaluate.py        test sets and scoring
│   └── test.ipynb         experiments
├── requirements.txt
└── .env                   OPENAI_API_KEY (not committed)
```

## Setup

Requires Python 3.10+ and an OpenAI API key.

```bash
python -m venv .rag
.rag\Scripts\activate          # Windows
# source .rag/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-key-here
```

Put the book in `data/The Adventures of Sherlock Holmes.txt` (plain text from [Project Gutenberg](https://www.gutenberg.org/ebooks/1661)).

## Usage

Run these from the project root.

```bash
python -m src.ingest      # once: chunk + embed the book, save to artifacts/
python -m src.rag         # ask a sample question
python -m src.evaluate    # run both test sets
```

## Roadmap

- [x] Chunking, embeddings, retrieval
- [x] Grounded answers with citations and refusals
- [x] Evaluation and tuning (one change at a time)
- [x] Refactor from notebook into modules
- [ ] FastAPI `/ask` endpoint
- [ ] Docker and live deployment
- [ ] RAGAS evaluation (faithfulness, context recall)
- [ ] Reliability: similarity threshold, prompt injection tests
- [ ] More books, metadata filtering, agentic RAG

## Data

*The Adventures of Sherlock Holmes* (1892) is in the public domain. The text comes from Project Gutenberg.
