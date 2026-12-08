"""Checkpoint tokenizers and incremental text decoding for the local server."""
import codecs
import hashlib
import json
from pathlib import Path


class Qwen4Tokenizer:
    def __init__(self, path):
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        # Load the reviewed tokenizer modules from the pinned Qwen release on disk.
        for name, expected in {
            "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
            "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
        }.items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"unsupported Qwen4 tokenizer revision at {name}")
        cls = get_class_from_dynamic_module("tokenization_qwen4.Qwen4Tokenizer", str(path), local_files_only=True)
        self.tokenizer = cls.from_pretrained(str(path), local_files_only=True)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.specials = frozenset(self.tokenizer.special_tokens.values())

    def apply_chat_template(self, messages, **kwargs):
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text) if not add_special_tokens else self.tokenizer.encode(text, add_special_tokens=True)

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        if skip_special_tokens:
            ids = [i for i in ids if i not in self.specials]
        return self.tokenizer.model.decode(ids)

    def stream_decoder(self):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        def append(ids, final):
            data = b"".join(self.tokenizer.model.decode_single_token_bytes(i) for i in ids if i not in self.specials)
            return decoder.decode(data, final=final)
        return append


def load_tokenizer(path):
    from transformers import AutoTokenizer
    path = Path(path)
    if json.loads((path / "config.json").read_bytes()).get("model_type") == "qwen4_moe":
        return Qwen4Tokenizer(path)
    return AutoTokenizer.from_pretrained(path, local_files_only=True)
