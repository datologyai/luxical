from pathlib import Path

from huggingface_hub import hf_hub_download

from luxical._native import ArrowTokenizer
from luxical.misc_utils import open_text_path


def load_arrow_tokenizer_from_pretrained(tokenizer_id: str) -> ArrowTokenizer:
    tokenizer_file = hf_hub_download(repo_id=tokenizer_id, filename="tokenizer.json")
    return load_arrow_tokenizer_from_file(tokenizer_file)


def load_arrow_tokenizer_from_file(tokenizer_file: Path | str) -> ArrowTokenizer:
    with open_text_path(tokenizer_file, "r") as f:
        tokenizer_state = f.read()
    return ArrowTokenizer(tokenizer_state)
