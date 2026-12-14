from src.retriever import Retriever
from src.generator import build_context, generate


class RAG:
    def __init__(self):
        self.retriever = Retriever()

    def ask(self, question):
        hits = self.retriever.retrieve(question)
        context = build_context(self.retriever.chunks, hits)
        return generate(question, context), hits


if __name__ == "__main__":
    rag = RAG()
    answer, hits = rag.ask("Where does Sherlock Holmes live?")
    print(answer)
    print("Chunks:", [i for i, _ in hits])