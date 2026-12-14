# Compare whole-frame and gaze-region appearance

The gaze study measures which generated image better matches what its owner wants to convey. Each owner rates a blinded pair for one creation brief. Both images draw on the same selected observations. Use separate outcomes and controls to test independent recall or practical benefit. Sellen et al. used separate measures for recollecting an event and knowing that it happened when they evaluated wearable-camera cues. [SenseCam study](https://www.microsoft.com/en-us/research/wp-content/uploads/2007/09/Do-life-logging-technologies-support-memory.pdf) · [Recall study](study.md)

Use the owner's stated intention as the rating criterion. Wearable images can contain several useful cues, including surrounding context. Gaze also reflects ordinary looking behavior. A region may emphasize a detail the owner wants to convey, capture an incidental glance or leave out relevant surroundings. [PrivacyPrimer study](https://ink.library.smu.edu.sg/sis_research/6748/) · [Jacob's eye-interaction experiments](https://www.cs.tufts.edu/~jacob/papers/tois.pdf#page=5)

## Prepare the trial

1. Use an owner-reviewed vault. For Aria input, enable `--visual-memory` and `--gaze-memory` during import and let the owner review both descriptors and approve creation use. A record needs both descriptors and a current creation grant to qualify. A negative reaction excludes it. A gaze estimate can be absent when calibration or timing checks fail. [Gaze capture and review](gaze-memory.md)
2. Ask the owner for a cue about what they want the image to convey. Fix it before showing any image. Use the same instructions for every trial. Predefine eligible cues and a trial order that varies across owners. Sample multiple distinct episodes or cues per owner if the study concerns individual differences. Avoid repeating the same comparison after the participant has seen it.
3. Fix the renderer, source budget, image size and seed policy in advance. Pilot with invented material first. Check that the viewer displays both slots at the same size and that people understand the choices. In a separate pilot with the intended population, record how often approved evidence qualifies, images are identical or neither image fits. Check for an A or B preference and inspect whether brief wording or conspicuous artifacts give away the study condition. Fix changes before collecting main-study judgments.

## Generate a pair

Run from the repository. Substitute paths inside the study's private storage for the example paths. Use a neutral filename and a fresh destination for each pair and key. For a private text cue, omit the example cue and enter your cue at the prompt.

```sh
uv run --locked aitwin --vault ../private-study/owner.vault contrast "water flowing past dark rocks" --context "illustrating my walks" --factor gaze --limit 3 --size 512 --seed 23 --output ../private-study/pair-01.zip --key-file ../private-study/key-01.json
```

The command ranks eligible observations once using whole-frame relevance. If you supply `--cue-image`, it matches that cue against whole-frame descriptors. You can also supply `--cue-audio`. The two arms use the same observation IDs, weights, captions, prompt, renderer, image size and seed. The command disables reaction weighting and learned activity choices in both arms. The `whole_frame` arm uses the selected observations' whole-frame descriptors as its appearance guide. The `gaze_region` arm uses their gaze-region descriptors as its appearance guide. The default renderer produces a seeded visual pattern. To use local Klein for both images, add `--klein-model .models/klein --device cuda`. Add `--semantic-model` with a local MiniLM directory to enable semantic text matching. If using `--before` or `--known-before`, specify the corresponding event-time or approval-time cutoff in the study protocol. [Appearance descriptors](visual-memory.md) · [Cutoff behavior](model.md#fit-from-evidence-saved-before-a-date)

The ZIP contains `A.png` and `B.png` with randomized slot assignments and an opaque trial ID. The private key records `factor` as `gaze`, the mapping to `whole_frame` and `gaze_region`, image digests and generation details. If there is no matching eligible evidence, record the trial as unavailable. If the vault changes during generation, review the current permissions before trying again. Keep the key separate from the ZIP. Use the blinded viewer for private review by the owner, then confirm permission to retain the rating and share the pair. Collect the owner's intention before any image preview.

## Collect and decode ratings

```sh
uv run --locked python scripts/study_contrast.py rate ../private-study/pair-01.zip ../private-study/response-01.json
uv run --locked python scripts/study_contrast.py decode ../private-study/response-01.json ../private-study/key-01.json
```

The viewer records the owner's intention before it shows the side-by-side images. Ask which image better matches that intention. Choose A or B if one matches better. Choose **Equally good** if both match about equally well. Choose **Neither** if both miss the intention. An explanation is optional. The facilitator decodes saved responses after rating. Decode verifies the trial ID and both image digests, then reports the selected condition or tie response and whether the two PNG files are byte-identical. Preserve the original responses, including choices on byte-identical pairs.

## Aggregate and report

Create a private CSV only after checking that each included trial remains authorized. Use one row per completed trial and repeat the same pseudonymous participant code across that owner's trials. Use exactly the columns shown below. Paths can be absolute or relative to the CSV. The command requires at least one trial and rejects duplicate trial IDs and feedback comparisons.

```csv
participant,response,facilitator
owner-01,response-01.json,key-01.json
owner-01,response-02.json,key-02.json
owner-02,response-03.json,key-03.json
```

```sh
uv run --locked python scripts/study_contrast.py analyze ../private-study/manifest.csv
```

The analysis reports participant and trial totals and counts byte-identical pairs. It reports A or B choices on those pairs as `image_selected`, alongside **Equally good** and **Neither** counts. For PNGs with different digests, it reports choices for each condition, **Equally good** and **Neither**. Among trials with different digests and a choice of A or B, it computes each owner's share of choices for the gaze-region image. It averages those shares with equal weight per contributing owner and reports the contributor count. The mean is `null` when nobody contributes a decisive choice. PNGs can have different digests and still look equally good. Keep the manifest, keys and source responses private.

Preregister eligibility, exclusions and the analysis before the main study. Track planned trials, unavailable pairs, missing or withdrawn ratings, invalid files and completed trials. Report the counts and denominators alongside the mean, including owners with zero decisive choices. Account for clustering by owner when estimating uncertainty across repeated trials. Discuss capture coverage, left or right position, how the briefs were chosen and the possibility that a particular rendering artifact affected ratings. Use the pilot to estimate how many participants and distinct cues per participant the main study needs.

## Handle withdrawals

A participant can withdraw the gaze descriptor, the creation grant or the entire observation. Use the vault's removal and withdrawal procedures. Stop showing affected pairs and remove their pending or distributed copies, keys and associated ratings according to the study's consent procedure. Vault withdrawal controls future generation. Study staff handle independently shared copies and analysis exports. Keep recordings, prompts, keys, vaults, images and free-text responses out of GitHub. Publish synthetic materials, analysis code and approved aggregate results. [Vault privacy and withdrawal](privacy.md) · [Removing a gaze descriptor](gaze-memory.md#search-and-create)

## Rehearse with synthetic material

Run the verifier to create synthetic stimuli, generate and decode blinded pairs, test withdrawal during rendering, and aggregate invented responses from two owners. The verifier creates its own temporary vault and removes its files when it finishes. [Rehearsal code](../scripts/verify_gaze_contrast.py)

```sh
uv run --locked python scripts/verify_gaze_contrast.py --check
```

## Verify the instrument

Run the synthetic check before a pilot. It generates blinded pairs, verifies that both arms use the same selected evidence and checks what happens after withdrawal. [Synthetic verifier](../scripts/verify_gaze_contrast.py)

```sh
uv run --locked python scripts/verify_gaze_contrast.py --check
```
