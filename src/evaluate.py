from src import config
from src.rag import RAG

TUNING_SET = [
    {"q": "What name does the masked visitor give himself when he first meets Holmes?", "any": ["Von Kramm"]},
    {"q": "Which woman does Holmes admire above all others?", "any": ["Irene Adler"]},
    {"q": "What is the name of the pawnbroker who visits Holmes about the Red-Headed League?", "any": ["Wilson"]},
    {"q": "Who is Helen Stoner's stepfather?", "any": ["Roylott"]},
    {"q": "What is Mr. Hatherley's profession?", "any": ["hydraulic"]},
    {"q": "What name is on the card tied to the goose's leg?", "any": ["Henry Baker"]},
    {"q": "Where does Sherlock Holmes live?", "any": ["Baker Street"]},
    {"q": "What does Holmes do when he wants to think over Mr. Wilson's problem?", "any": ["pipe"]},
    {"q": "Who is Professor Moriarty?", "any": None},
    {"q": "Who killed Sir Charles Baskerville?", "any": None},
]

FRESH_SET = [
    {"q": "What does the King of Bohemia want to get back from Irene Adler?", "any": ["photograph"]},
    {"q": "What was the speckled band in the story about Helen Stoner?", "any": ["snake", "adder", "serpent"]},
    {"q": "What did the notice on the door of the Red-Headed League's office say?", "any": ["dissolved"]},
    {"q": "Who is the beggar Hugh Boone really?", "any": ["St. Clair", "Neville"]},
    {"q": "Who is Mycroft Holmes?", "any": None},
]


def check(answer, expected_words):
    if expected_words is None:
        return config.REFUSAL.lower() in answer.lower()
    return any(w.lower() in answer.lower() for w in expected_words)


def run(rag, tests, name):
    passed = 0
    print(f"\n=== {name} ===")
    for n, t in enumerate(tests, 1):
        answer, hits = rag.ask(t["q"])
        ok = check(answer, t["any"])
        passed += ok
        print(f"{n} {'PASS' if ok else 'FAIL'} | chunks: {[i for i, _ in hits]}")
        if not ok:
            print("   ", answer)
    print(f"{name}: {passed}/{len(tests)}")


if __name__ == "__main__":
    rag = RAG()
    run(rag, TUNING_SET, "Tuning set")
    run(rag, FRESH_SET, "Fresh set")