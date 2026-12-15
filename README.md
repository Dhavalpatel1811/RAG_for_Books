# Sherlock Holmes RAG

**Live demo:** https://sherlock-rag-914583487865.europe-west1.run.app

A question answering system over *The Adventures of Sherlock Holmes* by Arthur Conan Doyle, built step by step to learn Retrieval-Augmented Generation (RAG) end to end: chunking, embeddings, hybrid retrieval, grounded generation with citations, evaluation, an API, Docker and cloud deployment.

Ask a question about the book, and the system finds the relevant passages and answers **only from them**, citing the chunk each fact came from. If the book doesn't contain the answer, it says so instead of guessing.

```
Q: Where does Sherlock Holmes live?
A: Sherlock Holmes lives in lodgings in Baker Street. [Chunk 3]

Q: Who is Professor Moriarty?
A: This information is not available in the Book.
```

The first question after a quiet period can take a few extra seconds while the server wakes up.

## Results

| Test set | Questions | Score |
|---|---|---|
| Tuning set (used to choose settings) | 10 | **9/10** |
| Fresh set (not used for tuning) | 5 | **4/5** |

Each set includes questions the book can't answer, to check that the model refuses instead of using outside knowledge.

Scores use an automatic key-word check, verified by hand where it was unclear. The sets are small, so treat them as a sanity check, not a benchmark. The fresh set scored 5/5 before data cleaning and 4/5 after; the failing question is a retrieval miss (see Known limitations).

## How it works

```
Book (.txt, Gutenberg header/footer removed)
  -> split into chunks (1000 characters, 150 overlap)          ingest.py
  -> embed each chunk (all-MiniLM-L6-v2), save to disk
Question (web page or POST /ask)                                api.py
  -> input check (3-500 characters) and rate limits
  -> top 10 chunks by meaning (cosine similarity)               retriever.py
   + top 3 chunks by keywords (BM25), added if not already in
  -> LLM answers only from those chunks, with citations         generator.py
  -> answer + cited passages + retrieved ids/scores + latency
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
| Rate limit | 10 questions per IP per day, 200 per day in total | Protects the OpenAI budget; blocked requests never reach the LLM |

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
| **Semantic top-10 + 3 keyword extras** | **9/10** | **Keep** |
| Remove Gutenberg header/footer (802 -> 773 chunks) | 9/10, fresh 4/5 | Keep: license text no longer appears in search results |

## Known limitations

- **Answer in a different chunk from the question's words.** "What name does the masked visitor give himself?" fails because the mask is described in a different chunk from the name. "Who is the beggar Hugh Boone really?" fails because the reveal chunk never mentions "Boone" or "beggar".
- **Confident wrong answers.** When retrieval misses the evidence, the LLM sometimes answers from a chunk that looks similar instead of refusing.
- **Global questions** such as "summarise the book" are out of scope: retrieval only sees a small slice of the book.
- **Not fully deterministic.** Even at temperature 0, the same question can occasionally get a different answer.
- **Rough scoring.** Key-word checks can give false passes and false fails; RAGAS with an LLM judge is the next step.
- **Small test sets** (15 questions), so a difference of one question can be noise.

## Project structure

```
RAG/
├── data/                  book text (Project Gutenberg, header/footer removed)
├── artifacts/             saved chunks and embeddings (created by ingest.py)
├── src/
│   ├── config.py          all settings, prompt and limits
│   ├── ingest.py          load, chunk, embed, save
│   ├── retriever.py       semantic + BM25 retrieval
│   ├── generator.py       prompt + OpenAI call
│   ├── rag.py             retrieve -> generate
│   ├── api.py             FastAPI app: /, /health, /ask, rate limits
│   ├── static/index.html  web page
│   ├── evaluate.py        test sets and scoring
│   └── test.ipynb         experiments
├── Dockerfile             builds the image; embeddings are created at build time
├── .dockerignore
├── .gcloudignore
├── requirements.txt
└── .env                   OPENAI_API_KEY (not committed)
```

## API

| Endpoint | Method | What it does |
|---|---|---|
| `/` | GET | Web page |
| `/health` | GET | `{"status": "ok", "ready": true}` once the model is loaded |
| `/ask` | POST | `{"question": "..."}` -> answer, cited passages, retrieved chunk ids and scores, latency, model |

Interactive docs at `/docs`. Errors: `422` for a question under 3 or over 500 characters, `429` when a rate limit is reached.

## Run locally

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

Put the book in `data/The Adventures of Sherlock Holmes.txt` (plain text from [Project Gutenberg](https://www.gutenberg.org/ebooks/1661), with the Gutenberg header and footer removed).

```bash
python -m src.ingest              # once: chunk + embed the book, save to artifacts/
python -m src.evaluate            # run both test sets
uvicorn src.api:app --reload      # web page at http://127.0.0.1:8000/
```

## Run with Docker

```bash
docker build -t sherlock-rag .
docker run -p 8000:8000 --env-file .env sherlock-rag
```

Open http://127.0.0.1:8000/. The image uses CPU-only PyTorch (about 550 MB) and builds the embeddings during `docker build`. The container uses about 590 MiB of RAM.

## Deploy to Google Cloud Run

The OpenAI key is stored in Secret Manager as `openai-api-key` and given to the container at run time, never put in the code or image.

```bash
gcloud run deploy sherlock-rag --source . --region europe-west1 \
  --memory 1Gi --cpu 1 --max-instances 1 --allow-unauthenticated \
  --port 8000 --set-secrets OPENAI_API_KEY=openai-api-key:latest
```

- `--port 8000`: the app listens on 8000; Cloud Run checks 8080 by default, so without this flag the startup check times out.
- `--max-instances 1`: caps cost; the service scales to zero when unused.
- The build service account needs `roles/run.builder`, and the runtime service account needs `roles/secretmanager.secretAccessor` on the secret.

## Roadmap

- [x] Chunking, embeddings, retrieval
- [x] Grounded answers with citations and refusals
- [x] Evaluation and tuning (one change at a time)
- [x] Refactor from notebook into modules
- [x] FastAPI `/ask` endpoint with input validation and rate limiting
- [x] Web UI
- [x] Docker and live deployment (Cloud Run)
- [ ] RAGAS evaluation (faithfulness, context recall), several runs per question
- [ ] Reliability: similarity threshold, prompt injection tests
- [ ] CI: run evaluation and tests on every change
- [ ] More books, metadata filtering, vector database, agentic RAG

## Data

*The Adventures of Sherlock Holmes* (1892) is in the public domain. The text comes from Project Gutenberg, with the Project Gutenberg header, footer and license removed.