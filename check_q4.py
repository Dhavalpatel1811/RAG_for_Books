from src.rag import RAG
rag = RAG()
for i in range(366, 374):
    if "st. clair" in rag.retriever.chunks[i].lower():
        print(f"--- {i} ---")
        print(rag.retriever.chunks[i][:400])