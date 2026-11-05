from typing import cast

from transformers import PreTrainedModel, PreTrainedTokenizerBase


class InferenceEngine:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        model: PreTrainedModel
    ):
        self.tokenizer = tokenizer
        self.model = model
        self.tokenizer.pad_token_id = tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"

    def build_prompts(self, messages: list[dict[str, str]]) -> list[str]:
        prompts = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        return cast(list[str], prompts)

    def generate(self, prompts: list[str]) -> list[str]:
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.1,
            do_sample=True
        ) #type: ignore

        input_length = inputs.input_ids.shape[1]
        generated_tokens = outputs[:, input_length:]

        raw_answers = self.tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True
        )
        return [ans.strip() for ans in raw_answers]
