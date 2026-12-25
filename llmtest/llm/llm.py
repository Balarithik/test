from unittest import result

from transformers import pipeline

pipe = pipeline("text-generation", model="openai-community/gpt2")

class LLM:
    def __init__(self):
        self.pipe = pipe

    def generate_text(self, prompt, max_new_tokens=50, num_return_sequences=1):
        result = self.pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            num_return_sequences=num_return_sequences
        )

        return result

