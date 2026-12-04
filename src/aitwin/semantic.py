"""CPU inference for the local all-MiniLM-L6-v2 ONNX checkpoint."""

from pathlib import Path

import numpy as np


class MiniLMEncoder:
    """A reusable pretrained encoder. Each call discards its input and activations."""

    def __init__(self, folder):
        folder = Path(folder)
        graph, vocabulary = folder / "onnx" / "model.onnx", folder / "tokenizer.json"
        if not graph.is_file() or not vocabulary.is_file():
            raise ValueError("MiniLM requires local onnx/model.onnx and tokenizer.json files.")
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ValueError("Install the semantic extra for local sentence encoding.") from exc
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(graph), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(vocabulary))
        self.tokenizer.enable_truncation(max_length=256)
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            raise ValueError("The MiniLM tokenizer must define [PAD].")
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")
        self.inputs = {v.name for v in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.inputs or self.inputs - {
            "input_ids",
            "attention_mask",
            "token_type_ids",
        }:
            raise ValueError("Expected a MiniLM token encoder.")

    def encode(self, texts):
        batches = []
        for start in range(0, len(texts), 16):
            chunks = self.tokenizer.encode_batch(texts[start : start + 16])
            ids = np.array([s.ids for s in chunks], dtype=np.int64)
            mask = np.array([s.attention_mask for s in chunks], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.array([s.type_ids for s in chunks], dtype=np.int64)
            tokens = self.session.run(None, feed)[0]
            if tokens.shape != (*ids.shape, 384) or not np.isfinite(tokens).all():
                raise ValueError("Expected finite 384-dimensional MiniLM token embeddings.")
            pooled = (tokens * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if (norms == 0).any():
                raise ValueError("The sentence encoder returned an empty representation.")
            batches.append((pooled / norms).astype(np.float32))
        return np.concatenate(batches) if batches else np.empty((0, 384), dtype=np.float32)


class DocumentEmbeddings:
    """Reuse approved document vectors across consecutive revisions of an unlocked session."""

    def __init__(self):
        self.vectors = {}

    def encode(self, documents, encoder):
        missing = list(dict.fromkeys(text for text in documents if text not in self.vectors))
        if missing:
            self.vectors.update(zip(missing, encoder.encode(missing), strict=True))
        return np.stack([self.vectors[text] for text in documents])

    def retain(self, documents):
        allowed = set(documents)
        self.vectors = {text: v for text, v in self.vectors.items() if text in allowed}
