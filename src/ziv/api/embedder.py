"""Lightweight ONNX sentence embedder used by Ziv."""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ziv.benchmark.telemetry import TelemetryCollector
from ziv.core.model_registry import MODEL_REGISTRY
from ziv.utils.config_utils import load_global_config
from ziv.utils.errors import ZivConfigError, ZivError, ZivModelVerificationError

logger = logging.getLogger(__name__)

LONG_CONTEXT_CAP = 384
LONG_CONTEXT_THRESHOLD = 8192


class LightEmbedder:
    """
    Lightweight ONNX Runtime sentence embedder.

    Supports:
    - Mean pooling and CLS pooling
    - Optional L2 normalization (when 2_Normalize/ exists in model_dir)
    - Optional benchmark telemetry collection without affecting production inference
    """

    def __init__(
        self,
        model_dir: str | Path,
        telemetry: TelemetryCollector | None = None,
    ) -> None:
        """Initialize tokenizer, pooling strategy, and ONNX Runtime session."""
        self.model_dir = Path(model_dir).resolve()
        self.telemetry: TelemetryCollector | None = telemetry

        if not self.model_dir.is_dir():
            raise ZivModelVerificationError(
                f"Model directory does not exist: {self.model_dir}"
            )

        model_meta = self._resolve_model_metadata()
        self.model_name: str = str(
            model_meta.get("model") or self.model_dir.name)
        self.embedding_dim: int = int(model_meta.get("embedding_dim") or 0)

        meta_length = int(model_meta.get("max_length") or 512)
        self.max_length: int = (
            LONG_CONTEXT_CAP
            if meta_length == LONG_CONTEXT_THRESHOLD
            else meta_length
        )
        self.pooling: str = str(model_meta.get("pooling") or "")

        self.pool_mean = False
        self.pool_cls = False
        self.do_normalize = False
        self.use_token_type_ids = False

        self.tokenizer: Tokenizer
        self.session: ort.InferenceSession

        # ==== Load components ==========
        self._load_tokenizer()
        self._load_pooling_config()
        self._load_session()

        # ==== Runtime optimizations ==========
        self._run_opts = ort.RunOptions()
        self._run_opts.add_run_config_entry(
            "memory.enable_memory_arena_shrinkage",
            "cpu:0",
        )

    # ==== Telemetry Helper ====================

    def _stage(self, name: str) -> AbstractContextManager[Any]:
        """Enter a telemetry stage if a collector is attached."""
        if self.telemetry is not None:
            return self.telemetry.stage(name)
        return nullcontext()

    # ==== Metadata Resolution ====================

    def _resolve_model_metadata(self) -> dict[str, Any]:
        """
        Resolve model metadata matching `self.model_dir`.

        Checks ~/.ziv/config.json by path first so `--model` server overrides
        use their own pooling and sequence length rather than `default_model`,
        then falls back to MODEL_REGISTRY by directory name.
        """
        try:
            config = load_global_config(repair=False)
            installed = config.get("installed_models", {})

            for meta in installed.values():
                raw_path = meta.get("path")
                if raw_path and Path(raw_path).resolve() == self.model_dir:
                    return meta

            default_model = config.get("default_model")
            if default_model and default_model in installed:
                default_meta = installed[default_model]
                if Path(default_meta.get("path", "")).name == self.model_dir.name:
                    return default_meta
        except ZivConfigError as exc:
            logger.debug(
                "Global config unavailable during embedder init: %s", exc)

        for spec in MODEL_REGISTRY.values():
            if spec.path.name == self.model_dir.name:
                return {
                    "model": spec.model,
                    "path": str(spec.path),
                    "embedding_dim": spec.embedding_dim,
                    "pooling": spec.pooling,
                    "max_length": spec.max_length,
                }

        raise ZivModelVerificationError(
            f"Could not resolve model metadata for directory: {self.model_dir}"
        )

    # ==== Tokenizer ====================

    def _detect_pad_token(self) -> tuple[str, int]:
        """Determine the pad token string and ID supported by the loaded tokenizer."""
        tokenizer_cfg_path = self.model_dir / "tokenizer_config.json"
        if tokenizer_cfg_path.is_file():
            try:
                cfg = json.loads(
                    tokenizer_cfg_path.read_text(encoding="utf-8"))
                pad_token = cfg.get("pad_token")
                if isinstance(pad_token, dict):
                    pad_token = pad_token.get("content")
                if isinstance(pad_token, str):
                    pad_id = self.tokenizer.token_to_id(pad_token)
                    if pad_id is not None:
                        return pad_token, pad_id
            except (OSError, json.JSONDecodeError) as exc:
                logger.debug("Could not read tokenizer_config.json: %s", exc)

        for candidate in ("[PAD]", "<pad>"):
            pad_id = self.tokenizer.token_to_id(candidate)
            if pad_id is not None:
                return candidate, pad_id

        return "[PAD]", 0

    def _load_tokenizer(self) -> None:
        """Load and configure the Hugging Face fast tokenizer."""
        tokenizer_path = self.model_dir / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise ZivModelVerificationError(
                f"tokenizer.json not found: {tokenizer_path}"
            )

        try:
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except Exception as exc:
            raise ZivModelVerificationError(
                f"Failed to load tokenizer from '{tokenizer_path}': {exc}"
            ) from exc

        pad_token, pad_id = self._detect_pad_token()
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(
            pad_id=pad_id,
            pad_token=pad_token,
            length=None,
        )
        logger.debug(
            "Tokenizer loaded (max_length=%d, pad_token=%r, pad_id=%d)",
            self.max_length,
            pad_token,
            pad_id,
        )

    # ==== Pooling ====================

    def _load_pooling_config(self) -> None:
        """Configure pooling strategy and optional L2 normalization."""
        if self.pooling == "mean":
            self.pool_mean = True
        elif self.pooling == "cls":
            self.pool_cls = True
        else:
            raise ZivModelVerificationError(
                f"Unsupported pooling strategy '{self.pooling}' for model '{self.model_name}'."
            )

        self.do_normalize = (self.model_dir / "2_Normalize").is_dir()

    # ==== ONNX Session ====================

    def _load_session(self) -> None:
        """Create and optimize the ONNX Runtime CPU inference session."""
        onnx_path = self.model_dir / "model.onnx"
        if not onnx_path.is_file():
            raise ZivModelVerificationError(
                f"model.onnx not found: {onnx_path}")

        session_options = ort.SessionOptions()
        session_options.enable_cpu_mem_arena = True
        session_options.enable_mem_pattern = True
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        cpu_threads = max(1, (os.cpu_count() or 1) // 2)
        session_options.intra_op_num_threads = cpu_threads
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        try:
            self.session = ort.InferenceSession(
                str(onnx_path),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise ZivModelVerificationError(
                f"Failed to initialize ONNX Runtime session for '{onnx_path}': {exc}"
            ) from exc

        input_names = {meta.name for meta in self.session.get_inputs()}
        self.use_token_type_ids = "token_type_ids" in input_names

        logger.info(
            "LightEmbedder loaded | model=%s | dim=%d | max_len=%d | "
            "pooling=%s | normalize=%s | token_type_ids=%s | threads=%d",
            self.model_name,
            self.embedding_dim,
            self.max_length,
            self.pooling,
            self.do_normalize,
            self.use_token_type_ids,
            cpu_threads,
        )

    # ==== Tokenization ====================

    def _tokenize(self, texts: list[str]) -> dict[str, np.ndarray]:
        """Convert input texts into padded ONNX input tensors."""
        tokenize_start = time.perf_counter()
        with self._stage("tokenization"):
            encoded = self.tokenizer.encode_batch(texts)
        tokenize_elapsed = time.perf_counter() - tokenize_start

        if self.telemetry is not None:
            self.telemetry.add_token_counts(
                [len(item.ids) for item in encoded])
            self.telemetry.add_tokenization_time(tokenize_elapsed)

        inputs: dict[str, np.ndarray] = {
            "input_ids": np.asarray(
                [item.ids for item in encoded],
                dtype=np.int64,
            ),
            "attention_mask": np.asarray(
                [item.attention_mask for item in encoded],
                dtype=np.int64,
            ),
        }

        if self.use_token_type_ids:
            inputs["token_type_ids"] = np.asarray(
                [item.type_ids for item in encoded],
                dtype=np.int64,
            )

        return inputs

    # ==== Pooling & Normalization ====================

    @staticmethod
    def _mean_pool(
        token_embeddings: np.ndarray,
        attention_mask: np.ndarray,
    ) -> np.ndarray:
        """Apply attention-mask-weighted mean pooling over sequence tokens."""
        mask = attention_mask.astype(np.float32)[..., np.newaxis]
        summed = (token_embeddings * mask).sum(axis=1)
        counts = mask.sum(axis=1).clip(min=1e-9)
        return summed / counts

    @staticmethod
    def _l2_normalize(embeddings: np.ndarray) -> np.ndarray:
        """Apply in-place L2 normalization to row vectors."""
        norms = np.linalg.norm(
            embeddings, axis=1, keepdims=True).clip(min=1e-12)
        embeddings /= norms
        return embeddings

    # ==== Encoding ====================

    def encode(self, texts: str | list[str]) -> np.ndarray:
        """Encode a string or list of strings into a 2D float32 embedding matrix."""
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        inputs = self._tokenize(texts)

        infer_start = time.perf_counter()
        try:
            with self._stage("inference"):
                outputs = self.session.run(
                    None,
                    inputs,
                    self._run_opts,
                )
        except Exception as exc:
            logger.exception(
                "ONNX inference failed on batch of %d text(s)", len(texts))
            raise ZivError(f"ONNX inference failed: {exc}") from exc

        infer_elapsed = time.perf_counter() - infer_start
        if self.telemetry is not None:
            self.telemetry.add_embedding_time(infer_elapsed)

        token_embeddings = np.asarray(outputs[0], dtype=np.float32)

        if self.pool_cls:
            embeddings = token_embeddings[:, 0, :]
        elif self.pool_mean:
            embeddings = self._mean_pool(
                token_embeddings,
                inputs["attention_mask"],
            )
        else:
            raise ZivModelVerificationError("No pooling strategy configured.")

        if self.do_normalize:
            embeddings = self._l2_normalize(embeddings)

        if self.embedding_dim == 0 and embeddings.ndim == 2:
            self.embedding_dim = int(embeddings.shape[1])

        return embeddings
