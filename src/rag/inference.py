"""Local generation with Qwen3, including a model-free stand-in."""

from collections.abc import Callable
from typing import Any, cast

from transformers import PreTrainedModel, PreTrainedTokenizerBase

OnInferenceProcessHook = Callable[[int], None]


class InferenceEngine:
    """Turn chat messages into answers with a causal language model."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        model: PreTrainedModel,
    ) -> None:
        """Store the tokenizer and the model used for generation.

        Args:
            tokenizer: Tokenizer of the loaded model.
            model: Causal language model placed on its runtime device.
        """
        self.tokenizer = tokenizer
        self.model = model
        self.tokenizer.pad_token_id = tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"

    def build_prompts(
        self, messages: list[list[dict[str, str]]]
    ) -> list[str]:
        """Render conversations into prompt strings.

        Args:
            messages: One conversation per question.

        Returns:
            Prompts ready to be tokenized, with thinking disabled.
        """
        prompts = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        return cast(list[str], prompts)

    def generate(
        self,
        prompts: list[str],
        batch_size: int = 3,
        on_process: OnInferenceProcessHook | None = None,
    ) -> list[str]:
        """Generate one answer per prompt.

        Args:
            prompts: Prompts produced by :meth:`build_prompts`.
            batch_size: Number of prompts decoded together.
            on_process: Called with the size of each decoded batch.

        Returns:
            Stripped answer text, in the same order as ``prompts``.
        """
        all_answers = []

        size = len(prompts)
        for i in range(0, size, batch_size):
            batch_prompts = prompts[i:min(i + batch_size, size)]

            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.model.device)

            generate = cast(Any, self.model.generate)
            outputs = generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.1,
                do_sample=True,
                use_cache=True,
            )

            input_length = inputs.input_ids.shape[1]
            generated_tokens = outputs[:, input_length:]

            raw_answers = self.tokenizer.batch_decode(
                generated_tokens, skip_special_tokens=True
            )

            all_answers.extend([ans.strip() for ans in raw_answers])

            if on_process is not None:
                on_process(len(batch_prompts))

        return all_answers


class InferenceEngineMocked(InferenceEngine):
    """Stand-in used by commands that search without generating text."""

    def __init__(self) -> None:
        """Skip loading a tokenizer and a model."""
