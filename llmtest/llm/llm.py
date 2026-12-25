from functools import lru_cache

from transformers import pipeline


@lru_cache(maxsize=1)
def _get_pipeline():
    return pipeline("text-generation", model="openai-community/gpt2")

class LLM:
    def __init__(self):
        self.pipe = _get_pipeline()

    def generate_text(self, prompt, max_new_tokens=50, num_return_sequences=1):
        result = self.pipe(
            prompt,
            max_new_tokens=max_new_tokens,
            num_return_sequences=num_return_sequences
        )

        return result

