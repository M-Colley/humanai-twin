# A blinded forest image comparison

A simulated owner asked both conditions to “Generate a photograph of a stream in a forest.” The owner had previously chosen one of two forest illustrations for the activity “illustrating my walks.” Both conditions could use the same two later-day variants. A fifth image had recall-only permission and contributed to neither output. The [participant packet](neural-before.zip) contains two PNGs labeled A and B.

## Open the participant packet

From the repository root, run the rating interface with a new response filename. The interface asks for an intention before displaying the images. It needs no vault or model weights.

```sh
uv run python scripts/study_contrast.py rate examples/feedback-contrast/neural-before.zip response.json
uv run python scripts/study_contrast.py decode response.json examples/feedback-contrast/neural-before.key.json
```

## What the verifier observed

The two eligible later sources had equal retrieval scores before feedback. The fixture deliberately taught a preference for the opposite of the untaught tie-break. In this run, the personal condition selected the autumn source and the baseline selected the winter source. Separately generated reference images from the normal `journey` command matched the two blinded files byte for byte. The 512 by 512 outputs depict an ochre birch-lined stream and a blue, snowy pine stream. Both used seed 23, one source, four denoising steps and guidance scale 1.0. The licensed FLUX.2 Klein 4B checkpoint ran locally on an RTX 5090. [Autumn image](../personal-forest/rowan.png) · [Winter image](../personal-forest/linden.png) · [Checkpoint and image hashes](report.json)

| Comparison | Mean absolute RGB channel difference on a 0 to 255 scale |
| --- | ---: |
| Learned appearance before withdrawal | 34.771 |
| Full neural generator before withdrawal | 98.312 |
| Learned appearance after forgetting the comparison | 0.000 |

After explicit withdrawal, all five synthetic observations remained and the comparison disappeared. Both appearance images matched the original baseline PNG. Identical files carry no pixel information about their randomized assignment. The matching trial ID and the separate facilitator key identify that assignment. These checks used synthetic inputs and recorded zero attempted Python network calls. They measure software behavior. Personal relevance requires participant judgments.

## Reproduce the packets

```sh
uv run python scripts/verify_contrast.py .research-output/contrast
uv run --extra generation python scripts/verify_contrast.py .research-output/contrast-gpu --klein-model .models/klein --device cuda
```

The first command regenerates the before and after appearance packets listed in the report. The second also verifies all 18 pinned checkpoint files and produces a new neural packet. Fresh vault IDs and independently randomized allocations can change which tied source and letter appear in each condition. The repository contains the neural participant packet, its synthetic decoding key and the verification measurements. [Runnable verification](../../scripts/verify_contrast.py)
