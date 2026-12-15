# When choices change

A new preference and a temporary exception can produce the same recent choices. HumanAI Twin lets the owner inspect both possible responses to those choices. The review leaves the active fit alone until the owner confirms a change.

## Try it with a forest stream

Run this command from the repository with [uv](https://docs.astral.sh/uv/) and Tk installed. The example creates a temporary vault with a public test passphrase. Use synthetic information only. Close the window to discard the example. Exported files have separate lifetimes.

```sh
uv run --locked python scripts/review_forest.py --desktop
```

1. Read the summary. The owner chose the autumn scene nine times and then chose winter three times. All twelve comparisons used the same two experiences. The two images retrieved by the new cue come from separate, transformed versions.
2. Compare the generated patterns and their source weights. Scroll to inspect the three choices. The base renderer shows color and texture. Select **Keep all choices** to leave the vault unchanged. Select **Find evidence** to see the current ranking.
3. Open **Review choices** again. Select **Use recent choices** and confirm. Select **Find evidence** to see the updated ranking. The activity now uses the three recent choices and new choices saved in this period.
4. Select the **Reset** record in **Library**. Choose **Forget selected** and confirm. Returning to the activity restores the earlier ranking while the supporting experiences remain available.

The scripted version selects the top source for the cue “Generate a photograph of a stream in a forest.” With the same local Klein checkpoint and seed 23, the three exports selected autumn, winter and autumn again. The first and third PNG files matched byte for byte on the test GPU. Each output matched the corresponding image from the [two-owner example](../examples/personal-forest/). The renderer received both a selected visual guide and its caption. The repeated lesson tests transfer between two related versions of the same scene. [Generation trace](../research/preference-review-forest.json)

| Keep all choices | Use recent choices |
| --- | --- |
| ![An autumn birch wood beside a stream](../examples/personal-forest/rowan.png) | ![A snowy pine wood beside a stream](../examples/personal-forest/linden.png) |

Run the first command for pattern synthesis. The second needs [local Klein weights](neural.md) and a CUDA device. Each command expects a fresh output directory. Exact neural image bytes depend on the runtime and hardware.

```sh
uv run --locked python scripts/review_forest.py --output forest-patterns
uv run --locked --extra generation python scripts/review_forest.py --klein PATH_TO_KLEIN --device cuda --output forest-klein
```

## Review your own activity

In **Personal activity**, name the activity and select recall or creation. Enter an optional text or media cue. Select **Review choices**. A comparison of the two possible rankings appears when the review can offer a change and the owner supplied a cue. The preview uses the current retrieval options. In base creation mode it renders a pair of 128-pixel patterns with the same seed. With Klein selected it shows the evidence and weights. The owner can request the final image separately.

The terminal review accepts a text query. It shows up to three matching sources per option across permitted modalities. The review includes private descriptions, times, tags, IDs and any approved appearance and sound summaries. Keep this output out of shared logs. Copy the confirmation value only if the proposed change fits the activity.

```sh
uv run aitwin review-preferences --context "illustrating my walks" --purpose create --query "forest stream"
uv run aitwin review-preferences --context "illustrating my walks" --purpose create --confirm TOKEN_FROM_REVIEW
uv run aitwin journey "forest stream" --context "illustrating my walks" --purpose create
```

The command checks the vault file, revision, activity, use, eligible choices and proposed boundary again. A later write requires a fresh preview. The confirmation identifies a change to the period for this entire activity and use. It applies beyond the cue used to illustrate its consequences. Evidence and weights can change with new observations and elapsed time.

### Decision rule

* The review uses the current period and the current versions of approved sources. It rejects stale source fingerprints. It excludes negative reactions for creation. It needs at least six eligible comparisons. An owner can also [start an empty period](preference-reset.md) at any time.
* The review sets aside the three most recently saved eligible choices. It fits the existing [paired logistic model](model.md) to the earlier decisions. All three predictions use one fit. The reference time for the 30-day weight half-life is the earliest timestamp of the three held-out choices. This is a reconstruction from retained records. Record a prospective prediction separately in a study that requires one.
* For each recent comparison, the model estimates the probability of the chosen source with the logistic function of the difference in learned utilities. A value at or below 0.35 counts as disagreement. A value at or above 0.65 counts as agreement. Other values count as uncertain. These thresholds and the three-choice window are design choices. Calibration in longitudinal use remains an empirical question.
* Three disagreements offer a new period if timestamps separate the old and recent choices. Repeated comparisons of the same pair remain visible as repetitions. Mixed evidence, uncertain predictions and clock conflicts leave the owner with their current history. The review never initiates a reset. A future-dated choice or reset for the same activity and use blocks new comparisons and both reset options until the clock catches up.
* The comparison for a supplied cue evaluates both candidate rankings at the same time with the same permitted observations. The first uses the whole active period, including the last three choices. The second uses only the three choices. Each ranking includes relevance and current reactions. A change in learned utility can leave the top result unchanged.
* Confirmation stores a reset event at the time of the decision. Its separate `retain_from` timestamp starts the period inclusively. The reset stores no source descriptions, comparison IDs or derived coefficients. A historical query before the reset keeps its earlier interpretation. Withdrawing a recent source removes its dependent comparisons. The start time stays fixed so an earlier choice cannot fill the gap. Forget the reset itself to undo the boundary. Older clients through 0.27 interpret the marker as a full reset.

## Reproduce the held-out test

```sh
uv run --locked python scripts/verify_preference_review.py --check
```

Eight synthetic histories cover two starting orientations and four trajectories. Each simulated owner chooses between new stripe images with equal captions on 15 days. The first twelve choices establish one orientation. The next three include zero, one, two or three reversals. The final pair arrives after review. The verifier checks all 24 recent predictions against an independent reconstruction from the earlier vault and one unseen pair at a time. It also tests undo, reapplication and withdrawal. [All 66 checks and trial outputs](../research/preference-review-results.json)

For each unanimous reversal, the model assigned the new orientation a probability of 0.263 under the full history and 0.801 under the recent period. The two histories led to opposite output orientations across three matched seeds each. The table evaluates the same predictions under two possible next choices. Squared error is the squared difference between the predicted probability and the binary outcome. Smaller values indicate a closer prediction.

| Next choice | Keep all | Use recent | Without learned feedback |
| --- | ---: | ---: | ---: |
| Continue the switch | 0.544 | 0.040 | 0.250 |
| Return to the earlier choice | 0.069 | 0.641 | 0.250 |

These are constructed alternatives for the same evidence. The test measures software behavior. A participant study would need individual decisions, later outcomes, time spent reviewing disagreements and reports of unwanted prompting.

## What happens when a receipt arrives during review?

The [agent lab](https://github.com/M-Colley/humanai-coordination/releases/tag/v0.13.0) runs three synthetic households, two suppliers and a coordinator on one computer. The last household uses one vault for its stock reminder and the forest choices. A signed pickup arrives while the owner has an unconfirmed preference change. The old confirmation fails. A fresh review preserves the predicted autumn and winter selections. Undo restores the original pixels. The receipt remains available to recall and stays out of creation.

Download the [original lab archive](https://github.com/M-Colley/humanai-coordination/releases/download/v0.13.0/agent-lab.zip) to the root of this checkout. The command verifies its SHA-256 digest before loading the exercise. The pinned Python dependencies use the published Coordination wheel. Initial installation requires a network connection.

```sh
uv run --no-project --python 3.12 --with . --with-requirements research/review-shop.txt python -B scripts/review_pickup.py agent-lab.zip
```

The script checks selected private strings against the exchange files and the group booking row. It compares the shop result against the original lab and keeps the creative feedback clock fixed across the stock update. The fixture models savings of 42p, 30p and 5p after household costs. It gives the shop 28p above its modeled alternative. The exercise uses scripted decisions and zero payments. Group totals and prior knowledge may disclose individual demand. A field evaluation needs separate households and shops, independent control of their devices and observed costs. [Combined exercise results](../research/preference-review-pickup.json)
