import hashlib
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
PREPROCESSING_VERSION = "minilm-title-abstract-v1"
DIMENSIONS = 384
MAX_TOKENS = 256


def document_input(title: str, abstract: str) -> str:
    return f"{title}\n{abstract}"


def content_hash(document: str) -> str:
    return hashlib.sha256(document.encode("utf-8")).hexdigest()


@dataclass
class EncodedDocuments:
    vectors: np.ndarray
    truncated: int


class DocumentEncoder(Protocol):
    @property
    def model_revision(self) -> str: ...

    @property
    def preprocessing_version(self) -> str: ...

    def encode_documents(self, documents: list[str]) -> EncodedDocuments: ...


class MiniLMEncoder:
    model_revision = MODEL_REVISION
    preprocessing_version = PREPROCESSING_VERSION

    def __init__(self, *, local_files_only: bool = False) -> None:
        self._local_files_only = local_files_only
        self._load_lock = Lock()

    @cached_property
    def _tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer.from_file(str(self._download("tokenizer.json")))
        tokenizer.enable_truncation(max_length=MAX_TOKENS)
        tokenizer.enable_padding(
            pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]"
        )
        return tokenizer

    @cached_property
    def _session(self) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("MINILM_THREADS", "4"))
        options.inter_op_num_threads = 1
        return ort.InferenceSession(
            self._download("onnx/model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def _download(self, filename: str) -> Path:
        cache = Path(os.environ.get("HF_HOME", ".cache/huggingface")) / "hub"
        return Path(
            hf_hub_download(
                MODEL_ID,
                filename,
                revision=self.model_revision,
                cache_dir=cache,
                local_files_only=self._local_files_only,
            )
        )

    def encode_documents(self, documents: list[str]) -> EncodedDocuments:
        if not documents:
            return EncodedDocuments(np.empty((0, DIMENSIONS), dtype=np.float32), 0)
        with self._load_lock:
            tokenizer, model = self._tokenizer, self._session
        encoded = tokenizer.encode_batch(documents)
        masks = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
        feed = {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": masks,
            "token_type_ids": np.asarray(
                [item.type_ids for item in encoded], dtype=np.int64
            ),
        }
        inputs = {item.name: feed[item.name] for item in model.get_inputs()}
        (tokens, *_) = model.run(None, inputs)
        if not isinstance(tokens, np.ndarray):
            raise TypeError("MiniLM did not return a dense token tensor")
        mask = masks[..., None].astype(np.float32)
        pooled = (tokens * mask).sum(axis=1) / mask.sum(axis=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if (
            pooled.shape != (len(documents), DIMENSIONS)
            or not np.isfinite(pooled).all()
            or not np.isfinite(norms).all()
            or (norms == 0).any()
        ):
            raise ValueError("MiniLM produced an invalid embedding")
        return EncodedDocuments(
            (pooled / norms).astype(np.float32),
            sum(bool(item.overflowing) for item in encoded),
        )

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_documents([" ".join(query.split())]).vectors[0]


search_encoder = MiniLMEncoder(local_files_only=True)
