# HumanAI Twin

HumanAI Twin is a local research toolkit for testing whether a person's experiences can improve memory retrieval and shape generated images. An owner reviews a sensory observation, records a reaction, and decides whether the observation can contribute to recall or creation. Each generated brief cites the observations it used. The owner can inspect, correct, restrict, back up or forget each experience.

Albrecht Schmidt's AI-Twin vision motivates the project. This repository is an independent implementation for HCI and ML researchers. The research audit compares existing systems, verifies repository capabilities and licenses, and identifies reusable work in M-Colley's public repositories. [MCML film](https://mcml.ai/news/2026-12-01-schmidt-research-film/) · [Research landscape](docs/landscape.md)

## One cue, two owners

Both synthetic owners received the cue “Generate a picture of a stream in a forest.” Rowan approved a memory of autumn birches and ochre stones. Linden approved a memory of snow, dusk and pines. The procedural renderer holds the composition fixed. The approved observations supply the palette, season, trees and water details. Removing each owner's forest observation makes the next brief abstain. The generated scenes illustrate the model's behavior. [Source observations and citation trace](examples/forest-stream/evidence.json)

| Rowan | Linden |
| --- | --- |
| ![Generated forest with amber birch trees and an ochre bank](examples/forest-stream/rowan.png) | ![Generated forest with snow, pines and a dusk sky](examples/forest-stream/linden.png) |

## Run it

The base installation needs Python 3.11 or newer. The desktop interface also needs Tk and a graphical session. The synthetic demo runs offline after installation and uses temporary encrypted vaults.

```shell
git clone https://github.com/M-Colley/humanai-twin.git
cd humanai-twin
uv sync --locked --python 3.12
uv run aitwin demo my-first-demo
uv run aitwin desktop
```

In the desktop app, create a vault and enter a passphrase. Enter a note or choose a local media file. Review the description and features, select the permitted uses, then save. Search for a cue, inspect the cited evidence and export a generated forest or stream. Lock the vault when finished. Models for classification and speech are optional.

For a terminal demonstration, the following commands use synthetic text. Each command prompts for the passphrase. Omitting the note or query argument opens an input prompt, which keeps its text out of shell history.

```shell
uv run aitwin init
uv run aitwin note "I followed a forest stream through autumn birches." --reaction positive --tag birch --tag autumn --use recall --use create
uv run aitwin recall "What do I remember about the stream?"
uv run aitwin draw "a stream in a forest" --output my-forest.png
uv run aitwin list
```

The default vault lives in the user's local application data directory. Pass `--vault PATH` before the command to select another file. Replace `ID` below with the identifier returned by `note` or `list`. New observations start with both model uses disabled. An encrypted backup opens with the same passphrase and preserves record IDs.

For held-out days, pass `--before 2026-01-15T00:00:00Z` to `recall`, `brief` or `draw`. The cutoff excludes later events before fitting either index. Add `--since` and `--modality` to select a specific period or input. The `timeline` command lists recall-permitted observations in event order. These views use the current permissions and corrections.

```shell
uv run aitwin edit ID --description "The forest stream was lined with pines." --tag pine --use recall
uv run aitwin show ID
uv run aitwin backup portable.vault
uv run aitwin forget ID
```

## What researchers can run

| Question | Implementation and evidence |
| --- | --- |
| What can the system capture? | Notes, local pictures, short PCM WAV files, owner-paired image and audio, a requested webcam frame, a bounded microphone clip, and sampled RGB frames from a Project Aria VRS recording. The base image encoder retains up to four colors. The base audio encoder retains duration and signal level. Optional SqueezeNet and Vosk models suggest object labels and transcribe speech locally. [Model setup](docs/models.md) · [Aria importer](docs/aria.md) |
| What changes with the owner? | Each permitted corpus determines its own TF-IDF vocabulary and term weights. Explicit positive and negative reactions fit a signed preference profile that can rerank an unrated observation. Optional MiniLM embeddings support paraphrase retrieval. A record's permissions apply before fitting. [Model and Python API](docs/model.md) |
| How does a memory change a generated image? | The procedural forest and stream renderer attributes each personal control to a source ID. A local FLUX.1-schnell adapter also accepts open-ended cues and approved descriptions. The base diffusion weights stay fixed. Its evidence list identifies the input to generation. Individual neural output pixels have no source attribution. [Generator setup and checkpoint requirements](docs/models.md) |
| What can a participant control? | Record creation, description, tags, reaction, stored features, model uses, deletion, vault locking and encrypted backup. Changing permissions rebuilds the model from eligible records on the next application query. [Data lifecycle and threat model](docs/privacy.md) |
| What can we measure? | A versioned synthetic corpus, ranking ablations, difficult negative queries, owner isolation, incremental arrival, permission withdrawal, forgetting and matched image pairs. The HCI protocol covers delayed recall, personal relevance and agency. [Evaluation](docs/evaluation.md) |

## Verification

Field researchers can start a time-limited laptop or rucksack session with selected devices, review the timing report and save individual drafts after the sensors stop. For an existing Aria recording, the importer uses each sampled frame's device timestamp and a supplied wall-clock anchor. [Field collection](docs/field.md) · [Glasses recording import](docs/aria.md)

The study instrument prepares counterbalanced assignments and scoring materials for testing delayed recall. The analysis reports participant-level differences and the number of usable paired observations. [Study instrument](docs/study.md)

```shell
uv run pytest -q
uv run python scripts/evaluate.py --details
uv run python scripts/benchmark_scale.py --sizes 100 1000
uv build
```

The software has no account or hosted inference endpoint. Installing dependencies and provisioning public checkpoints require network access. Model verification can run with Python networking blocked. Keep participant data and personal vaults outside the public repository. The MIT license covers this source code and the included synthetic examples. Each external model, dataset and SDK retains its own terms. [License](LICENSE) · [Model artifacts](docs/models.md)

## What remains open

The project implements a consented capture-to-generation workflow on a computer. A glasses system that runs throughout the day needs measured battery life, thermal behavior, bystander controls and recovery from disconnection. Lifelong use also needs a storage and learning strategy that can update and forget episodes efficiently over years. Cognitive and creative benefits require human evidence. The synthetic experiments and local performance measurements support engineering claims about this implementation. [Research evidence and outstanding experiments](docs/landscape.md) · [Evaluation protocol](docs/evaluation.md)
