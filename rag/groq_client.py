
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class GroqLLM:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        model = os.getenv("GROQ_MODEL")

        if not api_key or not model:
            raise ValueError(
                "Set GROQ_API_KEY and GROQ_MODEL in .env"
            )

        self.model = model

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a scientific literature "
                        "assistant. Answer using supplied "
                        "evidence and provide citations."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )

        return response.choices[0].message.content or ""
