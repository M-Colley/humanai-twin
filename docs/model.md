# Personal model

Each model fits two independent indexes in memory. The recall index contains observations with recall permission. The creation index contains observations with creation permission. An observation enters both indexes only when its permissions allow both uses. The Python API also accepts `excluded_ids` at construction. Rebuild the snapshot after any correction, permission change or deletion. A caller holding an older snapshot retains its contents.

## Retrieval and feedback

The encoder indexes the owner's descriptions and tags with sublinear term frequency, smoothed inverse document frequency and L2 normalization. Unicode word boundaries, case folding, English stop words and a short list of forest and stream aliases define the vocabulary. A cue needs at least one shared indexed term to retrieve a candidate. The tokenizer treats word order and negation as weak signals. The benchmark includes an unseen paraphrase and an ambiguous sense of “stream”. [Scikit-learn TF-IDF reference](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)

Let `x` denote a normalized observation vector. For each purpose, sum the vectors with positive reactions and divide by the number of positive reactions plus one. Repeat for negative reactions. Subtract the negative vector from the positive vector to obtain an owner-specific profile `p`. The ranking score is `cosine(query, x) × (1 + 0.25 × dot(x, p))`. The constant 0.25 bounds the contribution from reactions. It is a design parameter. Neutral and unspecified labels contribute to the vocabulary. The profile gives those labels zero weight. IDs break ties in ascending order.

Recall returns the final score, lexical similarity, profile projection and matched terms. The projection can re-rank an unrated episode when a term appears in an earlier rated episode. The index includes the candidate's own rating when one exists. A reaction describes a whole episode. Its learned associations can overgeneralize to unrelated aspects of that episode.

## Local semantic retrieval

`PersonalModel(records, semantic_model=folder)` adds the Apache-2.0 sentence-transformers/all-MiniLM-L6-v2 encoder. The local folder contains `tokenizer.json` and `onnx/model.onnx` from the same revision. The CPU backend truncates each input to 256 wordpieces, computes a mean over unmasked token embeddings and normalizes each vector. A `MiniLMEncoder` instance can share pretrained weights across fits. [Pinned model card and pooling procedure](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md)

Vault-backed semantic retrieval can reuse encrypted document vectors after reopening a format 2 vault. The fingerprint incorporates the graph and tokenizer contents, CPU encoding protocol and runtime versions. Historical filters and purpose grants still choose which records enter each fit. The current query is always encoded afresh. Direct `PersonalModel` and `Twin` calls on lists of records use memory alone. [Encrypted page cache](storage.md#reusing-a-model-snapshot)

Each candidate needs a query-to-observation cosine similarity of at least 0.40. The hybrid ranker combines 65% lexical similarity with 35% semantic similarity and then applies the same owner profile multiplier. The hit includes both component scores. The gate also applies when the query has an exact lexical match. This can suppress polysemy errors and can discard correct matches for rare terms. The Python argument `semantic_threshold` accepts values greater than zero and at most one. Validate any chosen threshold against independently labeled positives and hard negatives from the intended population.

The restart benchmark runs v0.8.0 and the current source in separate processes. It checks evidence IDs, documented corrections, creation grants, exclusions and score agreement. Each trial times an empty cache, an unchanged reopen, and a reopen after a correction and creation withdrawal. Timings start at vault unlock and exclude process startup, imports, model download and fixture generation.

```sh
uv run --locked --extra semantic python scripts/benchmark_semantic_reopen.py --semantic-model .models/semantic
```

With 2,048 synthetic observations, median first recall after reopening fell from 5.05 s to 0.48 s across three trials on one Windows host. After correcting one observation and revoking its creation grant, the reopen took 0.75 s. It encoded 102 documents from the affected page. The first fit encoded 1,638 distinct eligible documents and took 5.07 s. Evidence identities and exclusions matched in all 54 processes, and paired scores agreed within the configured tolerance. These timings measure one synthetic workload on one computer. [Raw trials, runtime versions and checkpoint digests](../research/semantic-reopen-results.json)

## Creation

The brief quotes up to the requested number of nonnegative matching observations. It returns the observation IDs, text and owner-supplied reactions. A separate list cites up to the same number of matching negative episodes and records their exclusion reason. New model fits discard revoked observations before learning vocabulary or preferences. An empty evidence list signals abstention.

The procedural renderer takes a forest cue, a stream cue or both. It uses the captured image palette and explicit scene tags from the highest-ranked supporting evidence for each visual control. The controls cover pine or birch trees, autumn or winter foliage, snow, sunrise, sunset, dusk, night, mist, rocks and rapids. Each supplied control retains its source ID. The remaining geometry and spatial layout follow a fixed drawing algorithm. Identical controls and subjects yield identical pixels within the same library version. A PNG export contains the rendered image. Evidence, source IDs and model state stay in the separate brief. [Pillow drawing reference](https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html)

The optional local FLUX renderer sends the cue to CLIP. It sends the cue, supported controls and every selected description to T5. The adapter checks both token budgets before generation. A cue that exceeds the checkpoint's CLIP limit or an evidence prompt that exceeds 256 T5 tokens produces a length-only error. Shorten the cue or descriptions, or lower `--limit` to select fewer episodes. Both renderers include a generic generation disclosure in PNG metadata. [Diffusion model setup](models.md)

## Python use

The procedural renderer requires at least one applicable visual control for a personal image. For example, a rapids tag affects a scene containing a stream. Researchers can pass `allow_generic=True` to render a matched reference image when the brief has evidence but lacks applicable controls. PNG metadata labels the output as a generated scene.

```python
from aitwin.model import PersonalModel, render_scene

records = [
    {
        "id": "walk-01",
        "description": "A forest stream passed a stand of birches.",
        "occurred_at": "2026-01-08T14:00:00+00:00",
        "modality": "image",
        "tags": ["birch", "mist"],
        "reaction": "positive",
        "uses": ["recall", "create"],
        "features": {"palette": ["#8aaf9b", "#e4ddc5"]},
    }
]
model = PersonalModel(records)
hits = model.recall("forest")
brief = model.brief("a stream in a forest")
render_scene(brief, "personal-stream.png")
```

The model excludes records with missing or empty purpose metadata before fitting. Set `uses` explicitly when importing participant data. Scene exports create a new file and preserve existing destinations.

### Image brief latency

The image brief scores the creation index once. It selects positive, neutral and unspecified observations for evidence and selects negative matches for the exclusion list before materializing record dictionaries. The returned text, evidence IDs, exclusions and visual controls matched v0.5.0 in four lexical benchmark cases. For 32,768 matching observations with no negative reactions, the median of three warm queries fell from 878.0 ms to 7.4 ms on one Windows host. This measurement excludes vault opening and fitting. Run `uv run --locked python scripts/benchmark_brief.py` from a clone with the v0.5.0 tag. [Replicate timings and runtime versions](../research/brief-latency-results.json)

## Fit an activity from owner feedback

An owner may reset the choice history for one activity and purpose. The latest applicable reset delimits the choices used for the fit. A [reviewed change](preference-review.md) can preserve the last three eligible decisions by recording a separate start time. A historical cutoff can evaluate an earlier period, subject to the current source grants and retained choices. Episode reactions continue to contribute to scoring. [Owner controls and rationale](preference-reset.md)

Use `LiveTwin` with an unlocked vault to capture a consistent revision, present a comparison and refresh after consent changes. The first call below proposes two alternatives. In an application, display their descriptions, timestamps and available appearance summaries. Store a choice only when the participant selects a winner.

```python
from aitwin.preferences import comparison
from aitwin.workflow import LiveTwin

live = LiveTwin(vault)
offer = live.current().assist("forest stream", "planning a walk", purpose="recall")
for alternative in offer["alternatives"]:
    print(alternative["source"]["id"], alternative["occurred_at"], alternative["description"])
if len(offer["alternatives"]) == 2:
    chosen = input("Preferred source ID, or Enter to skip: ").strip()
    if chosen:
        comparison(vault, offer, chosen)
next_result = live.current().assist("forest stream", "planning a walk", purpose="recall")
live.clear()
```

Each ranking row reports its base relevance, learned utility and up to three contributing decisions. The source mixture normalizes relevance weighted by the exponentiated utility. Decisions refer to the original source fingerprints, purpose and activity. Another application's change invalidates a stale offer. Correction or withdrawal of either original source removes the comparison. The next fit uses the remaining valid decisions. [End-to-end example](journey.md) · [Preference transfer measurements](workflow-evaluation.md)

## Fit from evidence saved before a date

Use `--known-before` on `timeline`, `recall`, `brief`, `draw`, `journey`, or `contrast` to select current record versions saved strictly before a timestamp with a UTC offset. This includes the approval times of activity choices and resets. Combine it with `--before` when the experience itself must also end before a cutoff. Enter **Knowledge cutoff** in the desktop recall controls or under **Options** in **Personal activity** to apply the same saved-version cutoff to both views. Return to current evidence to record choices or reset a preference.

```sh
uv run --locked aitwin --vault owner.vault journey "woodland stream" --context "remembering walks" --purpose recall --known-before 2026-01-07T18:00:00Z --before 2026-01-07T17:00:00Z
```

Every changed record version receives a timestamp from the host clock during its save. A late import, correction, or grant change can therefore alter what the current vault can reproduce about an earlier fit. A vault created under an earlier release may contain versions with unknown approval times. These records remain usable in the current view and are excluded by a knowledge cutoff. Check the acquisition clock before comparing timestamped runs. For a prospective comparison, capture both conditions from one authenticated revision during the study session. [Synthetic validation and interpretation](evaluation.md)
