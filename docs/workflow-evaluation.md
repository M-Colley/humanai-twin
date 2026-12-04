# Transfer of an owner's choice to new experiences

The activity-specific learner selected the intended observation in all 12 next-day queries. The same retrieval model with no feedback for the activity selected it in 6 of 12 queries. The local statistical image generator produced the intended orientation in all 12 outputs. These counts describe six synthetic owner histories constructed from three stimulus pairs. [Measured results](../research/workflow-results.json)

## Run the experiment

```shell
uv run python scripts/evaluate_workflow.py --check --output workflow-results.json
```

The script creates ordinary PNG and mono 16 kHz PCM16 WAV files, writes chronological manifests, starts separate encrypted vaults and supplies scripted answers to the installed `aitwin` CLI function. Every command parses the normal arguments and reopens the vault. Each generated PNG is read from disk. Temporary media and vaults are removed after execution. The JSON contains fixture parameters, per-layout measurements, environment versions and individual outcomes. The script exits with a nonzero status if an expected outcome fails. [Experiment code](../scripts/evaluate_workflow.py)

## Protocol

1. Each synthetic owner reviews two paired image and sound observations one minute apart on January 6. Both images have the same two colors in equal proportions. One shows vertical bands and the other horizontal bands. The experiment varies band width across the three stimulus pairs. The two observations share a tone, an edited caption and permissions for recall and creation.
2. The owner chooses one displayed source for “making a print” and the other for “planning a display.” A second owner receives the same media and reverses both choices. The simulated owner identifies the intended source by its saved ID. The review and choice interfaces receive the same actions as an interactive session. The script fixes the decision clock at noon UTC on January 6, 2026.
3. A second manifest supplies two new observations the following morning. Each image shifts the bands by one pixel. Captions change from “lesson” to “exhibit” for both layouts. Querying “exhibit” on January 7 selects the new sources with no lexical cue to orientation. Their IDs differ from both training IDs. An activity with no recorded choice supplies the baseline. Its two source weights are equal. The ranking tie can favor either random vault ID. The two opposing target orientations yield one successful baseline ranking per owner.
4. Both activities use the same seed to render a 128 × 128 PNG. The experiment reads luminance from each saved image. It computes mean absolute differences between adjacent pixels along the horizontal and vertical axes. The sign of `(horizontal - vertical) / (horizontal + vertical)` predicts the orientation. Positive values indicate vertical bands.
5. A historical cutoff before the new observations tests their exclusion. A separate recall query tests purpose isolation. A cutoff 60 days later tests decay. Withdrawing creation permission from one training source removes both choices, because each refers to both sources. Fresh queries check the surviving next-day evidence IDs and weights. Each new export must match the untaught PNG byte for byte. Restoring the training source's permission leaves the choice history empty.

## Observed results

Each simulated owner makes the opposite choice for the same activity 61 days after the initial lesson. The script queries the held-out exhibits at that later time and at the original January 7 cutoff. It then forgets the new comparison and queries the later activity again.

| Outcome | Result |
| --- | ---: |
| Next-day first-ranked source agrees with target, untaught activity | 6/12 |
| Next-day first-ranked source agrees with target, taught activity | 12/12 |
| Exported image has target orientation by pixel gradients | 12/12 |
| Target source weight one day after feedback | 0.6814 to 0.6816 |
| Target source weight 61 days after feedback | 0.5646 to 0.5647 |
| New opposite choice changes the same activity's first result | 6/6 owners |
| Earlier cutoff preserves the original result after the later choice | 6/6 owners |
| Forgetting the later choice restores the earlier preference | 6/6 owners |
| Source weights in each activity after withdrawal | 0.5 and 0.5 |
| New PNG matches untaught output after withdrawal | 12/12 |

The real and predicted layouts share only two classes. The repeated runs exchange the same targets across contexts and owners. These dependent counts characterize execution and sensitivity under controlled inputs. Recognizability of sources, quality of suggestions, subjective relevance, cognitive outcomes and long-term preference changes require participant data. Open-ended scene generation requires a separate checkpoint evaluation. [Study instrument](study.md) · [Neural generator](neural.md)
