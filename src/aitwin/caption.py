"""Generate an editable scene description with a local SmolVLM checkpoint."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _load(folder):
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise ValueError("Install the caption extra to use SmolVLM.") from exc
    options = {"local_files_only": True, "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(folder, **options)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    )
    model = (
        AutoModelForImageTextToText.from_pretrained(
            folder, use_safetensors=True, dtype=dtype, attn_implementation="eager", **options
        )
        .to(device)
        .eval()
    )
    return processor, model


def caption(image, folder):
    folder = Path(folder).resolve()
    if not (folder / "model.safetensors").is_file():
        raise ValueError("Choose the local SmolVLM-256M-Instruct directory.")
    processor, model = _load(str(folder))
    import torch

    question = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": "In one short sentence, name the main visible objects and their positions.",
                },
            ],
        }
    ]
    prompt = processor.apply_chat_template(question, add_generation_prompt=True, tokenize=False)
    batch = processor(text=prompt, images=[image], return_tensors="pt").to(
        model.device, model.dtype
    )
    with torch.inference_mode():
        tokens = model.generate(**batch, do_sample=False, max_new_tokens=64)
    generated = tokens[:, batch["input_ids"].shape[1] :]
    description = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    if generated.shape[1] == 64:
        end = max(description.rfind(mark) for mark in ".!?")
        if end >= 0:
            description = description[: end + 1]
    if not description:
        raise ValueError("The caption model returned no description.")
    return description
