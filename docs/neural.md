# Generating a scene from a learned visual guide

The optional neural renderer takes the owner's request, the permitted descriptions, and a new visual guide sampled from the selected memories. It uses the local FLUX.2 Klein 4B checkpoint for image-conditioned generation. A guide can steer colors, texture orientation and coarse placement even when two owners supply identical text. The pretrained generator supplies object shapes and scene detail from its prior. Source IDs identify the inputs to generation. Attribution of individual output pixels to a particular observation remains an open problem. [Black Forest Labs model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) · [Diffusers pipeline](https://huggingface.co/docs/diffusers/api/pipelines/flux2)

## Prepare the model

The upstream checkpoint uses the Apache-2.0 license. The required Diffusers component tensors occupy 15.96 GB in the pinned revision. Allow additional storage for tokenizers, configuration and any package caches. Inference also requires memory for the text encoder, image autoencoder, transformer and activations. CPU inference uses float32 and needs roughly 32 GB just for weights. A compatible CUDA build uses bfloat16 on supported devices and float16 otherwise. Installing the generation extra and downloading the model are preparation steps. [Pinned upstream files](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294)

```sh
uv sync --locked --python 3.12 --extra generation
uv run --no-sync python scripts/prepare_neural.py klein .models/klein
uv run --no-sync python scripts/prepare_neural.py klein .models/klein --verify-only
```

## Generate and review

```python
from aitwin.model import PersonalModel
from aitwin.neural import generate_neural

records = vault.records()
brief = PersonalModel(records).brief("Show a stream winding through a forest.")
image, trace = generate_neural(brief, records, ".models/klein", device="cuda", seed=23)
```

The selected records must contain at least one permitted visual descriptor. Each input image can contribute its encoder summary during owner-reviewed capture. The renderer rebuilds the guide from eligible observations and verifies each retained quotation against the current description and reaction. Selected audio, note and image descriptions with creation permission and positive weight contribute text. The text encoder accepts up to 512 tokens, including its chat template. An oversized prompt raises a length error before inference. Reduce the evidence count or shorten a reviewed description.

`generate_neural` returns an in-memory image and a provenance report. Applications can recheck the vault revision before showing or exporting the result. `render_neural` adds a PNG export for a caller-supplied snapshot. Both functions use four denoising steps and a guidance scale of 1.0. A supplied weight map can select an alternative learned from participant feedback. The top-level evidence IDs list the observations whose descriptions enter the prompt in the selected order. The guide trace identifies each visual contributor and its normalized weight. A zero weight excludes both inputs from that observation.

## Reproduce the visual intervention

```sh
uv run --no-sync python scripts/verify_neural.py .models/klein .research-output/neural-check --device cuda
```

The instrument constructs vertical and horizontal patterns from the same four colors. Both conditions use the same record ID, description, owner cue, seed, model and image dimensions. A third run repeats the first guide. The report compares the mean absolute RGB channel difference between the two guide orientations with the difference on the repeat. It reports package versions, prompt token counts, source weights, fitted statistics and attempted Python network calls. A positive difference exceeding the repeat difference demonstrates sensitivity to the learned guide. It leaves personal relevance, fidelity to a lived place and recognizability for human evaluation. The output directory contains only synthetic examples.
