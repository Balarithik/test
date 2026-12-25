from functools import lru_cache

from transformers import pipeline


@lru_cache(maxsize=1)
def _get_pipeline():
    return pipeline("text-generation", model="openai-community/gpt2")


class LLM:
    def __init__(self):
        self.pipe = _get_pipeline()

    def generate_text(self, prompt, max_new_tokens=64, num_return_sequences=1):
        tokenizer = self.pipe.tokenizer
        model = self.pipe.model
        context_limit = getattr(model.config, "n_positions", tokenizer.model_max_length)
        max_new_tokens = min(max_new_tokens, context_limit - 1)
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1.")

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=context_limit - max_new_tokens,
        ).to(self.pipe.device)
        input_length = inputs["input_ids"].shape[-1]
        generated_tokens = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            max_time=60.0,
            num_return_sequences=num_return_sequences,
            pad_token_id=tokenizer.eos_token_id,
        )
        completions = tokenizer.batch_decode(
            generated_tokens[:, input_length:],
            skip_special_tokens=True,
        )

        return [
            {"generated_text": f"{prompt}{completion}"}
            for completion in completions
        ]

