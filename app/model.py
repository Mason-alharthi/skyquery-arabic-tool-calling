from pathlib import Path
import json

from llama_cpp import Llama
from transformers import AutoTokenizer


REPO = Path(__file__).resolve().parent.parent

MODEL_PATH = REPO / "models" / "qwen3-1.7b-q4_k_m.gguf"

TOKENIZER_PATH = REPO / "models" / "tokenizer"

SYSTEM_PATH = (
    REPO
    / "configs"
    / "prompts"
    / "system_v1.txt"
)

TOOLS_PATH = (
    REPO
    / "configs"
    / "tools_v1.2.json"
)


class ModelRunner:
    """
    Contract v1.6

    - local tokenizer
    - apply_chat_template(...)
    - tools enabled
    - enable_thinking=False
    - create_completion(raw prompt)
    - temperature=0
    - seed=0
    """

    def __init__(
        self,
        model_path=None,
        n_ctx=4096,
        n_threads=8,
        n_gpu_layers=0,
    ):
        self.model_path = str(
            model_path or MODEL_PATH
        )

        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.n_gpu_layers = n_gpu_layers

        # the training rows carry system_v1 without its final newline (fixed 10 Dec)
        self.system_prompt = SYSTEM_PATH.read_text(
            encoding="utf-8"
        ).rstrip("\n")

        with open(
            TOOLS_PATH,
            "r",
            encoding="utf-8",
        ) as f:
            self.tools = json.load(f)

        self.tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER_PATH,
            local_files_only=True,
        )

        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_gpu_layers=self.n_gpu_layers,
            seed=0,
            verbose=False,
        )

    def build_messages(
        self,
        user_message,
        extra_messages=None,
    ):
        messages = [
            {
                "role": "system",
                "content": self.system_prompt,
            }
        ]

        if extra_messages:
            messages.extend(extra_messages)

        messages.append(
            {
                "role": "user",
                "content": user_message,
            }
        )

        return messages

    def render_prompt(
        self,
        messages,
    ):
        return self.tokenizer.apply_chat_template(
            messages,
            tools=self.tools,
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=False,
        )

    def generate(
        self,
        messages,
        max_tokens=256,
    ):
        prompt = self.render_prompt(
            messages
        )

        response = self.llm.create_completion(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0,
            stop=["<|im_end|>"],
        )

        text = (
            response["choices"][0]["text"]
            .strip()
        )

        return text

    def token_id_check(
        self,
        messages,
    ):
        text = self.render_prompt(
            messages
        )

        hf_ids = self.tokenizer(
            text,
            add_special_tokens=False,
        )["input_ids"]

        gguf_ids = self.llm.tokenize(
            text.encode(),
            special=True,
        )

        return {
            "equal": hf_ids == gguf_ids,
            "prompt_tokens": len(hf_ids),
        }