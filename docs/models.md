# Optional model files

HumanAI Twin runs its default retrieval and procedural renderer without pretrained weights. The optional models below add local image classification, speech recognition, sentence embeddings and diffusion. Python 3.11 or later can prepare the files using the standard library. The inference examples use Python 3.12 and the project's dependency lock.

## Prepare only the groups you need

Run these commands from the repository root. The example uses a workspace-relative destination. Choose a separate local directory for long-lived installations and use that path in the commands below.

```console
python scripts/prepare_models.py --dest .models vision speech semantic fixtures
uv sync --locked --python 3.12 --extra sense --extra semantic
```

| Group | Prepared path | Download and purpose |
| --- | --- | --- |
| `vision` | `.models/vision/` | 5.0 MB. SqueezeNet 1.1, ONNX opset 7, and 1,000 class labels in model order. The encoder returns the three highest-scoring labels and a color palette. [ONNX model and license](https://huggingface.co/onnxmodelzoo/squeezenet1.1-7/tree/61e525224ad479521059f4586bcacf50ad3627ca) · [Label file](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/synset.txt) |
| `speech` | `.models/speech/vosk-model-small-en-us-0.15/` | 41.2 MB compressed. Vosk small US English model 0.15. The script keeps the verified ZIP alongside the unpacked model for subsequent offline checks. The publisher lists an Apache-2.0 license for this model. [Vosk model catalogue](https://alphacephei.com/vosk/models) |
| `semantic` | `.models/semantic/` | 90.9 MB. The all-MiniLM-L6-v2 tokenizer and ONNX graph produce a 384-dimensional text representation with attention-masked mean pooling and normalization. The runtime truncates each input to 256 tokens. [Model card, Apache-2.0](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) |
| `fixtures` | `.models/fixtures/dog.jpg`, `.models/fixtures/test.wav` | 0.93 MB. A public image classification example and a public spoken-digit recording. The two files have independent origins. Pairing them exercises software integration. [PyTorch image](https://github.com/pytorch/hub/blob/c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5/images/dog.jpg) · [Vosk recording](https://github.com/alphacep/vosk-api/blob/3be6700ffe40f9af15c988f1dea247ad4d16ec76/python/example/test.wav) |
| `tiny-flux` | `.models/tiny-flux/` | 1.31 MB across 17 files. This small Hugging Face test checkpoint exercises pipeline loading, denoising and PNG output. Its images have no validated semantic or aesthetic quality. The upstream repository does not declare a model-card license. [Test checkpoint](https://huggingface.co/hf-internal-testing/tiny-flux-pipe/tree/a98bc4ec6a80c47c477ed22d7e81c79872d9c723) |

The preparation script records a SHA256 digest for each download. It verifies existing files, stages and verifies new downloads, then installs them. It also checks extracted Vosk files against the verified archive. If an existing file has a different digest, the command reports the mismatch and preserves that file. A directory previously prepared with this script can serve as a read-only cache for another installation. These commands use only the selected groups. [Download manifest and verification code](../scripts/prepare_models.py)

```console
python scripts/prepare_models.py --dest .models --offline vision speech semantic fixtures
python scripts/prepare_models.py --dest study-models --cache .models --offline vision fixtures
```

## Verify inference on public inputs

Create a fresh study vault and use a passphrase at the prompt. The capture command previews a paired image and audio observation. Confirm persistence when the preview matches the intended input. Specifying a timestamp and both uses makes the test repeatable. The personal records remain local to the chosen vault. These commands use the environment created by `uv sync`.

```console
uv run --no-sync aitwin --vault smoke.vault init
uv run --no-sync aitwin --vault smoke.vault capture --image .models/fixtures/dog.jpg --with-audio .models/fixtures/test.wav --vision-model .models/vision --speech-model .models/speech/vosk-model-small-en-us-0.15 --at 2026-01-01T12:00:00Z --tag dog --use recall --use create
uv run --no-sync aitwin --vault smoke.vault recall "Samoyed dog and a speech transcript of spoken digits one zero zero" --semantic-model .models/semantic
```

The verified preview ranked Samoyed, Pomeranian and papillon as the three image classes. The transcript began with “one zero zero zero one” and contained recognition errors. The paired description and the full query above produced a MiniLM cosine similarity of about 0.70. On this pair, the single word “dog” scored 0.37, below the default 0.40 semantic threshold. The successful query returns the saved observation identifier. Classification scores, transcript text and successful retrieval on this single pair are integration checks. A study of participant outcomes requires independent observations and labels.

For a diffusion smoke test, add the generation environment and the tiny checkpoint. Choose a new output path for each run. The example fixes the seed. Record dependency versions, device and model revisions when comparing conditions. Floating-point results can vary across drivers and devices.

```console
python scripts/prepare_models.py --dest .models tiny-flux
uv sync --locked --python 3.12 --extra sense --extra semantic --extra generation
uv run --no-sync aitwin --vault smoke.vault draw dog --flux-model .models/tiny-flux --device cpu --seed 1 --output tiny-smoke.png
```

## Local scene captions

SmolVLM-256M-Instruct proposes a one-sentence description from a frame. The participant sees the suggestion during review and can edit or discard it. The pinned model uses Apache-2.0. Its 12 files occupy 517,886,820 bytes. The loader uses local safetensors, disables remote model code and keeps the pretrained weights in memory across frames. A test on the public dog photograph produced “The main visible objects are a white dog sitting on the grass, and there are plants behind the dog.” The offline verifier observed zero attempted Python socket connections. A single correct example gives no estimate of caption accuracy. [Publisher's model card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [Pinned artifact digests](../research/checkpoints.json)

```sh
uv sync --locked --python 3.12 --extra caption
uv run --no-sync python scripts/prepare_neural.py caption .models/caption
uv run --no-sync python scripts/prepare_models.py --dest .models fixtures
uv run --no-sync python scripts/verify_models.py .models --caption .models/caption
uv run --no-sync aitwin capture --image .models/fixtures/dog.jpg --vision-model .models/caption --visual-memory
```

Pass the same folder as `--vision-model` during a field session, Aria import or manifest review. [End-to-end walkthrough](journey.md)

## Full FLUX.1-schnell for semantic image generation

For image-conditioned generation with an owner-learned visual guide, use the local FLUX.2 Klein workflow. [Klein setup and intervention](neural.md)

Black Forest Labs publishes FLUX.1-schnell under Apache-2.0 and requires users to accept its Hugging Face access conditions. The transformer contains 12 billion parameters. Revision `169573f54945f633efbe126a40a5676b4228363c` contains **33.72 GB (31.4 GiB) of Diffusers component weights**, calculated from the published shard sizes. Allow additional disk space for tokenizers, configuration, temporary downloads and the Hugging Face cache. [Publisher's model card](https://huggingface.co/black-forest-labs/FLUX.1-schnell) · [Pinned files and sizes](https://huggingface.co/black-forest-labs/FLUX.1-schnell/tree/169573f54945f633efbe126a40a5676b4228363c)

After accepting access, authenticate with the Hugging Face CLI in the intended environment. This optional command selects the Diffusers layout and skips duplicate standalone weight bundles at the repository root.

```console
uv run --no-sync hf auth login
uv run --no-sync hf download black-forest-labs/FLUX.1-schnell --revision 169573f54945f633efbe126a40a5676b4228363c --local-dir .models/flux-schnell --include "model_index.json" --include "*/*"
uv run --no-sync aitwin --vault smoke.vault draw dog --flux-model .models/flux-schnell --device cuda --seed 1 --output dog-schnell.png
```

The renderer loads the complete pipeline onto the selected device. It uses bfloat16 on CUDA hardware that supports it and float32 otherwise. Plan for more device memory than the weight files alone, plus sufficient host RAM for loading. The float32 weight footprint approaches twice the stored bfloat16 size. Available memory, resolution and installed libraries determine whether a particular device can run the pipeline. The renderer uses four denoising steps, guidance scale 0 and a 512 by 512 default image. The full checkpoint has not been executed in this project verification. [Local renderer](../src/aitwin/generation.py) · [Diffusers FLUX pipeline documentation](https://huggingface.co/docs/diffusers/api/pipelines/flux)
