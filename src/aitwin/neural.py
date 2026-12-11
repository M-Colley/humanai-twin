"""Condition a local image model on a synthetic guide learned from approved observations."""

from pathlib import Path

from .images import save_generated_png
from .visual_memory import creation_sources, render_visual

_LIMIT = 512


def _conditions(brief, records, *, weights, seed, size):
    if brief.get("purpose", "create") != "create":
        raise ValueError("Choose a creation brief for neural generation.")
    query = brief.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Provide a cue for neural image generation.")
    ids = brief.get("evidence_ids")
    quotes = brief.get("evidence")
    if not isinstance(ids, list) or not isinstance(quotes, list) or not ids:
        raise ValueError("Generate a new brief with current evidence before neural synthesis.")
    if any(not isinstance(q, dict) for q in quotes) or [q.get("id") for q in quotes] != ids:
        raise ValueError("The evidence IDs and quotes must agree. Generate a fresh brief.")
    current = {row["id"]: row for row, _weight in creation_sources(records, ids, weights)}
    guide, provenance = render_visual(
        current.values(), ids, seed=seed, size=size, weights=weights
    )
    descriptions = []
    for q in quotes:
        if q["id"] not in current:
            continue
        source = current[q["id"]]
        description = source.get("description")
        if (
            not isinstance(description, str)
            or not description.strip()
            or description != q.get("description")
            or source.get("reaction", "unspecified") != q.get("reaction", "unspecified")
        ):
            raise ValueError("The selected observation changed. Generate a fresh brief.")
        descriptions.append(description.strip())
    prompt = (
        f"Create an original image for this request: {query.strip()}\n"
        "The reference is a synthetic color and texture guide. Translate its broad color regions "
        "and dominant texture directions into subjects, surfaces and lighting in the requested "
        "style. Use these observations as context:\n" + "\n".join(descriptions)
    )
    return guide, provenance, list(current), prompt


def _load(folder, device):
    try:
        import torch
        from diffusers import Flux2KleinPipeline
    except ImportError as exc:
        raise ValueError("Install the generation extra to use local FLUX.2 Klein.") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select CPU or install a compatible CUDA runtime.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable. Select CPU or a supported Apple GPU.")
    dtype = {"cpu": torch.float32, "mps": torch.float16}.get(device)
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipeline = Flux2KleinPipeline.from_pretrained(
        str(folder.resolve()), local_files_only=True, use_safetensors=True, dtype=dtype
    ).to(device)
    return pipeline, torch


class KleinRenderer:
    """Reuse one local checkpoint for a sequence of renders on the same device."""

    def __init__(self, model_dir, *, device="cpu"):
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError("Choose cpu, cuda or mps for neural generation.")
        self.folder = Path(model_dir)
        if not (self.folder / "model_index.json").is_file():
            raise ValueError("Choose a complete local FLUX.2 Klein 4B Diffusers directory.")
        self.device = device
        self._backend = None

    def generate(self, brief, records, *, weights=None, seed=0, size=512):
        """Validate each observation and start a fresh seeded draw for this brief."""
        if type(size) is not int or size % 16 or not 64 <= size <= 1024:
            raise ValueError("Choose a neural image size divisible by 16 between 64 and 1024.")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Choose a seed between 0 and 2^63-1.")
        guide, provenance, text_ids, prompt = _conditions(
            brief, records, weights=weights, seed=seed, size=size
        )
        if self._backend is None:
            self._backend = _load(self.folder, self.device)
        pipeline, torch = self._backend
        # Mirror the upstream Qwen chat template, including the think-token prefix.
        text = pipeline.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = pipeline.tokenizer(text, truncation=False, verbose=False)["input_ids"]
        if len(ids) > _LIMIT:
            raise ValueError(
                "Shorten the cue or evidence descriptions. The encoder accepts 512 tokens."
            )
        with torch.inference_mode():
            result = pipeline(
                image=guide,
                prompt=prompt,
                width=size,
                height=size,
                max_sequence_length=_LIMIT,
                num_inference_steps=4,
                guidance_scale=1.0,
                generator=torch.Generator("cpu").manual_seed(seed),
            ).images[0]
        return result, {
            "model": "Flux2KleinPipeline",
            "guide": provenance,
            "evidence_ids": text_ids,
            "weights": provenance["weights"],
            "seed": seed,
            "size": size,
            "steps": 4,
            "device": self.device,
            "prompt_tokens": len(ids),
        }


def generate_neural(brief, records, model_dir, *, weights=None, seed=0, device="cpu", size=512):
    """Generate in memory so the caller can recheck permissions immediately before export."""
    return KleinRenderer(model_dir, device=device).generate(
        brief, records, weights=weights, seed=seed, size=size
    )


def render_neural(
    brief, records, destination, model_dir, *, weights=None, seed=0, device="cpu", size=512
):
    """Export the generated scene from a supplied snapshot and return its provenance."""
    if Path(destination).exists():
        raise FileExistsError(destination)
    image, trace = generate_neural(
        brief, records, model_dir, weights=weights, seed=seed, device=device, size=size
    )
    save_generated_png(image, destination)
    return trace
