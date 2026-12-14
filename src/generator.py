from dotenv import load_dotenv
from openai import OpenAI
from src import config

load_dotenv(config.ROOT / ".env")
client = OpenAI()


def build_context(chunks, hits):
    return "\n\n".join(f"[Chunk {i}]\n{chunks[i]}" for i, _ in hits)


def generate(question, context):
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_TOKENS,
        messages=[
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": config.USER_TEMPLATE.format(
                context=context, question=question)},
        ],
    )
    return response.choices[0].message.content