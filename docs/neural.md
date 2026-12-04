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

### Full checkpoint results

The two generated scenes share a forest stream composition and differ in the course of the channel, the riverbanks and the placement of trees and stones. The mean absolute channel difference was 26.950 on the 0 to 255 scale. At least one channel changed in 99.903% of the pixels. Repeating the vertical guide produced a byte-identical PNG. The horizontal gradient fractions of the two guides were 0.901 and 0.096. In their corresponding photographs the fractions were 0.456 and 0.463. The experiment establishes sensitivity to the learned guide. It gives little evidence for transfer of its global texture direction into this pair of photographs. [Full-resolution repeat](../examples/neural-forest/repeat.png) · [Hashes, descriptors, measurements and traces](../examples/neural-forest/report.json)

| Vertical source | Horizontal source |
| --- | --- |
| [![A stream with a wide foreground and a bright opening in the canopy](../examples/neural-forest/vertical.png)](../examples/neural-forest/vertical.png) | [![A stream with a narrower bend, more visible rocks and denser distant trees](../examples/neural-forest/horizontal.png)](../examples/neural-forest/horizontal.png) |
| [Synthetic stimulus](../examples/neural-forest/vertical-stimulus.png) · [Learned guide](../examples/neural-forest/vertical-guide.png) | [Synthetic stimulus](../examples/neural-forest/horizontal-stimulus.png) · [Learned guide](../examples/neural-forest/horizontal-guide.png) |

The 512 by 512 pixel runs used seed 23 and four denoising steps on an NVIDIA GeForce RTX 5090 under CUDA 13.0. Model loading, generation and export took 16.67, 11.35 and 11.04 seconds in that order. Peak PyTorch device allocation was 16.71 GB in each run. The instrument recorded zero attempted Python network calls. Each of the 18 checkpoint files matched the published revision. [Checkpoint manifest](../research/checkpoints.json) · [Verification script](../scripts/verify_neural.py)

## Teach two owners from the same experiences

Two simulated owners encountered the same pair of synthetic forest illustrations on January 6. Each first-day record had the same caption, “I stopped at a footbridge on my walk.” Rowan selected the autumn illustration for the activity “illustrating my walks.” Linden selected the winter illustration for the same activity. On January 7 both encountered the same two cropped, mirrored and dimmed variants. The later records had their own visual summaries and season-specific descriptions. Only the two earlier experiences served as comparison labels. [First-day autumn stimulus](../examples/forest-stream/rowan.png) · [First-day winter stimulus](../examples/forest-stream/linden.png) · [Later autumn variant](../examples/personal-forest/later-autumn.png) · [Later winter variant](../examples/personal-forest/later-winter.png)

Both owners requested “Generate a photograph of a stream in a forest.” The two later variants had equal base relevance scores of 0.425554. Each owner’s learned ranking selected its matching later variant as the sole source. The generated scenes differ in season, tree species, foreground rocks and snow cover. The mean absolute channel difference was 98.312 on the 0 to 255 scale. Both exports used the same trained checkpoint, seed 23 and image dimensions. The instrument recorded zero attempted Python network calls. [Evidence, feedback effects, sources and image hashes](../examples/personal-forest/report.json)

| Rowan preferred the autumn scene | Linden preferred the winter scene |
| --- | --- |
| [![Golden birches and ochre stones beside a rushing stream](../examples/personal-forest/rowan.png)](../examples/personal-forest/rowan.png) | [![A stream beneath dark pines, blue shadows and snow-covered banks](../examples/personal-forest/linden.png)](../examples/personal-forest/linden.png) |

The training captions were identical, so the preference model could distinguish the first-day options through their visual summaries. After selection, both the later description and its learned visual guide conditioned the neural decoder. This comparison demonstrates transfer to deterministic transformations of two illustrations. Independent locations, real preferences and the personal relevance of the results require participant data. The controlled guide experiment above isolates the visual route with identical text.

```sh
uv run --no-sync python scripts/personal_forest.py .models/klein .research-output/personal-forest --device cuda
```
