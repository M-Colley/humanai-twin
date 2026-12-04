"""Render a personal scene with a local FLUX.1 Diffusers checkpoint."""

from pathlib import Path

from .images import save_generated_png

_T5_TOKEN_LIMIT = 256


def _fit_text(tokenizer, text, limit, instruction):
    # Diffusers logs the discarded text verbatim when it truncates private input.
    ids = tokenizer(text, truncation=False, verbose=False)["input_ids"]
    if len(ids) > limit:
        raise ValueError(f"{instruction} The encoder accepts up to {limit} tokens.")


def render_flux(brief, model_dir, destination, *, seed=1, size=512, steps=4, device="cpu"):
    if Path(destination).exists():
        raise FileExistsError(destination)
    image = generate_flux(brief, model_dir, seed=seed, size=size, steps=steps, device=device)
    return save_generated_png(image, destination)


def generate_flux(brief, model_dir, *, seed=1, size=512, steps=4, device="cpu"):
    """Load trusted local safetensors and condition generation on approved descriptions."""
    folder = Path(model_dir)
    if not (folder / "model_index.json").is_file():
        raise ValueError("Choose a complete local FLUX.1 Diffusers directory.")
    evidence = brief.get("evidence", [])
    if not evidence:
        raise ValueError("A personal image needs at least one approved matching experience.")
    if device not in {"cpu", "cuda", "mps"} or not 1 <= steps <= 64:
        raise ValueError("Choose cpu, cuda or mps, and 1 to 64 diffusion steps.")
    if size % 16 or not 64 <= size <= 1024:
        raise ValueError("Choose a size divisible by 16 between 64 and 1024.")
    try:
        import torch
        from diffusers import FluxPipeline
    except ImportError as exc:
        raise ValueError("Install the generation extra to use local diffusion.") from exc
    dtype = (
        torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    )
    pipeline = FluxPipeline.from_pretrained(
        str(folder.resolve()), local_files_only=True, use_safetensors=True, dtype=dtype
    ).to(device)
    # Omit record identifiers, exclusion reasons and other private metadata from conditioning.
    controls = brief.get("scene", {}).get("controls", {})
    cues = [
        key if value is True else str(value)
        for key, value in controls.items()
        if key != "palette"
    ]
    cues.extend(controls.get("palette", []))
    prompt = ". ".join(
        filter(
            None,
            (brief["query"], ", ".join(cues), " ".join(item["description"] for item in evidence)),
        )
    )
    # CLIP receives the task cue. T5 receives the cue and every cited description.
    _fit_text(
        pipeline.tokenizer, brief["query"], pipeline.tokenizer_max_length, "Shorten the cue."
    )
    _fit_text(
        pipeline.tokenizer_2,
        prompt,
        _T5_TOKEN_LIMIT,
        "Shorten the cue or evidence descriptions, or reduce --limit.",
    )
    with torch.inference_mode():
        result = pipeline(
            prompt=brief["query"],
            prompt_2=prompt,
            width=size,
            height=size,
            num_inference_steps=steps,
            guidance_scale=0.0,
            max_sequence_length=_T5_TOKEN_LIMIT,
            generator=torch.Generator("cpu").manual_seed(seed),
        ).images[0]
    return result
