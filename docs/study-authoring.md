# Matched creative authoring study

The authoring instrument runs two matched production blocks. Participants write and revise an image prompt, inspect generated candidates, select a final image, and rate its fit to their stated intention. One block uses the owner's reactions and learned activity comparisons. The other uses the same source pool and retrieval method with both feedback signals disabled. Both use current creation grants and exclude records with negative reactions. The study estimates the effect of that combined feedback condition. [Evaluation protocol](evaluation.md#participant-protocol)

Each group of four enrollment slots crosses condition order with brief order. Attempt index determines the seed within a participant. The screen, duration, attempt budget, evidence limit, dimensions, local checkpoint and retrieval configuration stay fixed within the session. The fixed retrieval cue selects evidence for its brief. The participant's edited text conditions the neural renderer. The initial warm-up uses a synthetic guide. The timed window starts when the participant chooses **Begin block** and governs new submissions. An already submitted render can finish after that deadline. Retrying it reuses its reserved prompt and seed. Skipping it spends the reserved attempt. Review and final selection may continue after the render window.

## Prepare and run

Start with a local owner vault containing approved visual evidence for both retrieval cues. Teach comparisons in the study activity before sealing the enrollment. Use the same private configuration across the cohort. Choose the condition allocation seed before enrollment. Slots start at zero. The two briefs should be comparable in difficulty, and their wording will be shared with judges. [Provision the local renderer](neural.md#prepare-the-model)

```json
{
  "briefs": [
    "Design an original poster about a forest path.",
    "Design an original poster about a forest stream."
  ],
  "retrieval_cues": ["forest path", "forest stream"],
  "context": "nature posters",
  "seed": 812,
  "duration_seconds": 180,
  "attempt_limit": 4,
  "size": 512,
  "limit": 3
}
```

```sh
uv run --no-sync python scripts/study_authoring.py prepare --source owner.vault --journal study.vault --config task.json --index 0 --klein .models/klein --device cuda
uv run --no-sync python scripts/study_authoring.py run --source owner.vault --journal study.vault --klein .models/klein --device cuda
```

Use `--rehearsal` in place of `--klein` for a procedural dry run. The procedural renderer checks retrieval, ordering, export and study controls. The neural path applies edits to the authored prompt. A session binds the source vault revision from enrollment. If a source record, permission or preference changes, prepare a fresh session. The journal holds draft prompts, intention, images and traces under a separate passphrase. The participant window conceals condition, seed and evidence provenance. Keep the journal on the participant-controlled computer.

Preparation checks both conditions for each cue against one owner vault snapshot. Every condition needs a relevant creation-permitted visual guide. Repair a missing guide before preparing the session. The private terminal receipt and encrypted journal record brief numbers, source counts, and whether the evidence order or mixture weights differ between the conditions. Equal values preserve eligibility and document the inputs the renderer would receive from each condition. The study measures differences participants and judges experience. Keep the receipt with the facilitator. Earlier journals check guide eligibility before reserving a new attempt.

Administer the published Creativity Support Index immediately after each block. Collect the same 15 factor comparisons once for the matched task type. Import the response file after the session using `csi --source owner.vault --journal study.vault responses.json`. The private file contains `pairs`, `first_ratings` and `second_ratings`. Each pair is a factor ID, a second factor ID and the chosen ID. Each block maps factor IDs to the two 0 to 10 items. Use JSON `null` for a missing block. The factor IDs are `collaboration`, `enjoyment`, `exploration`, `expressiveness`, `immersion` and `results_worth_effort`. For the published solo scoring convention, use two null responses for collaboration when it is inapplicable. Keep the owner-rated intention fit as a separate outcome. [Creativity Support Index](https://doi.org/10.1145/2617588)

## Share selected work and judge it blind

The owner previews each final image and decides whether to share it. Release verifies the current owner vault revision and journal approval. It writes an image contribution and a separate facilitator key on the owner's computer. The key links each approved artifact to the enrollment slot, brief, block order, condition, attempt count and any intention-fit or creativity-support scores. The journal holds the underlying survey responses, intention text, prompts and evidence. Give judges the aggregated packet. Give the facilitator approved contributions and their separate keys under the study's consent protocol. Study staff can combine and decode authorized files without access to a participant vault or passphrase. Arrange removal of downstream copies through the study withdrawal procedure after any file has been shared.

```sh
uv run --locked python scripts/study_authoring.py release --source owner.vault --journal study.vault contribution.zip facilitator-key.json
uv run --locked python scripts/study_authoring.py pack judge.zip contribution.zip
uv run --locked python scripts/study_authoring.py judge judge.zip judge-01.json
uv run --locked python scripts/study_authoring.py decode judge.zip judge-01.json reviewed-01.json facilitator-key.json
```

Provide every approved contribution as an additional argument to `pack`. Provide its facilitator key to `decode`. Judge packets contain sanitized PNGs, generic briefs, opaque artifact IDs and content digests. Each judge receives an independently shuffled view. Use one rating file per judge. The condition-linked result verifies image digests before matching creativity scores rated from 1 to 7. Intention fit refers to the intention the owner states after seeing the alternatives. Keep condition-linked files with the study team. Track enrollment and missing-work denominators separately under the study consent protocol. Report judge agreement. [Consensual assessment technique](https://doi.org/10.1037/0022-3514.43.5.997)

## Reproduce a software rehearsal

```sh
uv run --locked python scripts/verify_authoring.py
```

The verifier stages four synthetic owners with crossed assignments in separate encrypted vaults. It checks equal seeds, source revision stability, local owner release, image digest preservation, blinding and condition-linked score recovery. One synthetic owner withholds a final image. A later permission withdrawal stops new release from the enrolled session. All 25 checks passed. The scores are synthetic. Participant outcomes require a study. [Recorded rehearsal](../research/authoring-rehearsal-results.json)
