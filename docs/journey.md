# Run an owner-controlled AI twin session

An episode is an observation the participant reviewed. A comparison records which of two episodes the participant prefers for one activity and one permitted use. These records form the personal model's training data. The participant can open the same encrypted vault on a later day, inspect a decision and remove it. The shared caption and generation checkpoints are installed locally. [Model ownership and storage](storage.md)

## Collect and review

Install the toolkit with `uv sync --locked --python 3.12`. Run `uv run aitwin init` once to create a vault in the local application data directory. Use `uv run aitwin desktop` for one-shot captures and activity comparisons. Select **Capture and review → Local models → Encode spatial patterns for personal images** before choosing a picture. Review the description, reaction and allowed uses before saving.

For a recorded walk, put a UTF-8 JSON Lines manifest beside the selected image and WAV files. Each line represents one sample. Its timestamp includes the time zone. The optional note and reaction come from the owner. This example pairs two camera frames with microphone clips.

```jsonl
{"at":"2026-01-06T10:00:00Z","image":"bank.png","audio":"bank.wav","note":"The forest stream passed under birches."}
{"at":"2026-01-06T10:02:00Z","image":"bridge.png","audio":"bridge.wav","note":"The forest stream ran past a timber bridge."}
```

```sh
uv run aitwin journey "forest stream" --manifest walk.jsonl --stream january-walk --visual-memory --context "planning a quiet walk" --use recall --use create --teach --output first-walk.png
```

Each prompt displays an editable episode. Press `e` to correct its text, `r` to report a reaction, `u` to change permitted uses, `c` to clear encoded features, or `x` to inspect and split a proposed group. Add `--audio-memory` to propose broad sound bands from the WAV inputs. Press `b` to remove a proposed sound summary. Press `s` to save. Enter skips the episode. The `--use` arguments propose permissions for this review. Omitting them leaves both uses off. Reuse the stream name for retries of the same immutable acquisition. Supply a new stream name for another recording. Revisiting saved slots preserves their current permissions. [Sound summary](audio-memory.md) · [Grouping and retry behavior](episodes.md)

The `session` command samples a selected camera or microphone for a bounded interval. The `aria` command accepts an existing wearable recording. Both can propose multimodal episodes and write the approved results into this same vault. A subsequent `journey` query reads them directly. [Live collection](field.md) · [Aria recording import](aria.md)

## Learn a choice and use it on another day

The comparison prompt shows two relevant observations with their capture times and any available appearance and sound summaries. The desktop creation view also shows a synthesized pattern for each visual alternative. Selecting one records an activity preference. Skipping leaves the model untouched. Comparing the same sources for a different activity can yield a different recommendation.

Choose **Review choices** to compare the last three decisions with the earlier model. Enter a cue before opening the review to inspect the effect on the ranking. [Compare two possible histories](preference-review.md)

Choose **Reset learned choices** to start with an empty choice history. The reset starts a new period for the selected use and keeps the prior choices available for inspection. [Reset and undo controls](preference-reset.md)

```sh
uv run aitwin journey "forest stream" --context "planning a quiet walk" --teach
uv run aitwin journey "forest stream" --context "sketching bridges" --teach
uv run aitwin journey "forest stream" --context "planning a quiet walk" --output later-walk.png
uv run aitwin journey "bridge" --purpose recall --context "remembering my route" --around-seconds 600
```

Import a later walk before the third command to test transfer to new sources. Choose a new output filename for every export. The recall command quotes matching memories and looks for the closest permitted observations on each side. A neighbor qualifies when its direction is certain and its entire possible gap lies within ten minutes. The result gives a range when a gap has uncertainty and includes each candidate whose timing still permits it to be the closest. Observations with unbounded timing stay available to ordinary recall. The current vault supplies the corrected descriptions and permissions.

### Set a cutoff for a prospective study

Historical activity views reject new comparisons. Image export verifies that the activity and the brief use the same event and approval cutoffs. Enter a complete timestamp with a UTC offset for each supplied boundary.

Use `--before` to fit on observations whose latest possible end precedes the cutoff. The same cutoff excludes choices made at or after it. When a history command also accepts `--since`, an observation qualifies when its earliest possible start falls on or after that boundary. For a recording with calibrated timing, these comparisons use the full saved uncertainty bound, including the final microphone sample.

Aria observations with unbounded wall-clock uncertainty stay available to ordinary recall under the owner's permissions. Time-filtered recall and creation exclude those observations. Unmeasured host receipt and changes to the saved Aria wall time both leave wall-clock uncertainty unbounded. An explicit live anchor supplies the operator's timing assertion and inherits its accuracy. An SDK latency estimate without an error bound leaves the timing unverified for a prospective cutoff.

## Recall distinct encounters from densely sampled periods

When recording frequently, several top matches can describe the same scene. Add `--group-repeats-within 300` to choose one representative among similar observations of the same modality within five minutes. The desktop **Personal activity** tab offers the same setting under **Options**.

```sh
uv run aitwin journey "bridge" --purpose recall --context "remembering my route" --group-repeats-within 300
```

The selector considers matching observations in their final feedback-adjusted order. It keeps the first observation in each group and can reach distinct encounters beyond the initial result page. Each later match is compared with the retained representatives. A repeat qualifies when the greatest possible gap between the capture spans fits the window. Unmeasured timing leaves observations separate. The result reports how many nearby repeats the selector encountered before filling the recall and comparison slots. Turn the option off to inspect individual matches. The owner can edit a source or recall it individually.

Run `uv run --locked python scripts/verify_recall_groups.py` to test three cues in a synthetic owner history with repeated captures, distinct same-day and next-day encounters and changes to recall permission. In the 65,929-observation run, the ordinary command filled its first three slots with repeats for each cue. Grouping exposed all three encounters. After withdrawing recall permission from one encounter, both remaining encounters were available in the reopened vault. Pass `--background 65536` to reproduce this catalog size. [Synthetic results](../research/recall-groups-results.json)

## Review an older record

Open the desktop **Library** to see the most recently saved records. Each page shows up to 100 records in save order. **Newer**, **Older** and **Go to page** move through the history. A backdated note appears at the top when first saved. Its displayed time still describes the recorded event.

Select a row and choose **Review selected**, or paste a cited record ID into **Review by ID**. Paging preserves your open draft. If another connection forgets the record you are editing, the desktop clears that draft when it refreshes. **Forget selected** applies to the revision displayed when you open the confirmation. After another connection changes the vault, review the refreshed record before confirming again.

Researchers can reproduce these actions in a graphical session. With 65,536 synthetic observations, the library loaded 100 rows and opened page 656 on demand. Median unlock through Tk idle layout fell from 2.09 s to 0.50 s across three runs per version on one Windows host. The benchmark uses a withdrawn Tk window and measures software latency. [Raw desktop trials](../research/library-pages-results.json)

```sh
uv run --locked python scripts/verify_library_pages.py --records 65536 --baseline v0.9.0 --trials 3
```

## What the personal model learns

The retrieval model screens sources for the requested purpose and cue. A paired logistic model learns from comparisons in the named activity. Its inputs combine word and phrase features with an optional 122-dimensional appearance vector. The model can score an unseen episode that resembles earlier alternatives. It scores candidates in batches of 64 and stops when the largest possible remaining score cannot improve the result. This preserves the preferred source among arbitrarily many equally relevant text matches. Older decisions receive less weight with a half-life of 30 days. This decay constant is an experimental choice. The ranking trace identifies the strongest contributing decisions for each selected source. [Controlled transfer and reversal tests](workflow-evaluation.md)

The base image export is a synthetic color and texture field. It can reveal what the personal model learned when descriptions and palettes match. Add a local Klein checkpoint for an open-ended scene. Its four denoising steps receive the learned guide, current permitted descriptions and the owner's request. At least one relevant approved visual descriptor is needed. Relevant approved notes and transcripts can also condition the image. [Descriptor specification](visual-memory.md) · [Neural checkpoint and verification](neural.md)

```sh
uv run --extra generation aitwin journey "a stream in a forest" --context "planning a quiet walk" --klein-model .models/klein --device cuda --output imagined-stream.png
```

In the desktop **Personal activity** tab, select the local Klein folder and inference device under **Options**. Review the sources and choose **Save generated image**. The model runs in a separate local process while the interface remains usable. **Cancel generation** or locking the vault terminates the request. The desktop checks the source revision before publishing the image to a new file.

## Compare what feedback changed for one owner

Run `contrast` on a vault that contains relevant, creation-permitted observations with approved visual descriptors. Both images use the same cue, activity, vault revision, evaluation time, renderer, image size and seed. Both conditions respect the owner's exclusions. The baseline sets reaction weighting to zero and ignores learned activity choices. The personal condition uses both forms of feedback. The comparison measures their combined contribution given this owner's memories. Either condition can produce the same image.

```sh
uv run aitwin --vault owner.vault contrast "a stream in a forest" --context "illustrating my walks" --output pair.zip --key-file facilitator.json --seed 23 --size 512
```

The default renderer samples the approved visual descriptors locally. Add `--klein-model .models/klein --device cuda` to render both images with a single loaded Klein checkpoint. Each draw starts from the same seed. Both arms can use the same optional local text encoder through `--semantic-model`. The CLI creates a new ZIP after both renders finish and the vault revision passes a final check. If the owner edits the vault during inference, rerun with the current permissions.

The ZIP contains `A.png` and `B.png` with randomly assigned labels. Each PNG identifies the image as generated. An opaque trial code in the ZIP comment identifies the pair. The command creates both named files exclusively. A retry with the same names preserves the existing pair and key. Omitting `--key-file` sends the private key to standard output for programmatic use. Keep `facilitator.json` private. It identifies the condition for each image, the image digest, source observations, weights and feedback used for selection. Only share the images the owner approves. A generated scene can reveal recognizable details through its pixels. Independent exports have their own lifetime.

For an intention-fit task, start the local viewer with the ZIP alone. The participant records what they intend before seeing the pair. They can choose A, B, equally good or neither and give a reason. The facilitator decodes the response separately. The decoder checks the trial code and both image digests against the private key. Store the response privately because it contains the participant's own words. A preference for one image answers this cue-specific question. Measuring a change in creative ability requires a participant study. [Participant protocol](evaluation.md)

```sh
uv run --locked python scripts/study_contrast.py rate pair.zip response.json
uv run --locked python scripts/study_contrast.py decode response.json facilitator.json
```

Try the viewer with the public synthetic packet. The rehearsal ran the same 512-pixel FLUX.2 Klein checkpoint and seed for both conditions. One synthetic choice switched the selected source from a snowy stream to autumn birches. In the procedural condition, forgetting that choice restored the original baseline PNG byte for byte. [Synthetic packet](../examples/feedback-contrast/neural-before.zip) · [Synthetic key](../examples/feedback-contrast/neural-before.key.json) · [Reproduction results](../examples/feedback-contrast/report.json)

```sh
uv run --locked python scripts/verify_contrast.py .research-output/feedback-contrast
```

Add `--klein-model .models/klein --device cuda` to repeat the neural generation. The script verifies the checkpoint and compares the packet digests with reference images made through the ordinary `journey` command.

Use `contrast --factor gaze` to hold source selection fixed and vary whole-frame and gaze-region appearance. The gaze workflow includes participant-level summaries of repeated trials. [Matched gaze study](gaze-study.md)

## Correct, withdraw and resume

The desktop **Library** includes interval withdrawal and replay protection review. Preview the affected observations before applying a change. [Desktop and command-line ownership controls](privacy.md#withdraw-an-interval-after-review)

Use `aitwin withdraw` to preview and confirm the withdrawal of a recorded interval. The preview lists groups that overlap a boundary, activity comparisons that depend on the selected records and observations whose timing needs individual review. [Interval withdrawal](privacy.md#withdraw-an-interval-after-review)

In the library, edit a source's description or permitted uses, or select a comparison and forget it. On the command line, use `aitwin show ID`, `aitwin edit ID --use recall` or `aitwin forget ID`. A changed source invalidates its dependent comparisons across activities in the same transaction. A later query recomputes the model from current evidence. Image export checks the authenticated vault revision after generation. Concurrent changes require reviewing a fresh result. An already exported image or independent backup has its own lifetime. [Privacy and retention](privacy.md)

The current vault format supports authenticated segments, encrypted dependency links, replay recovery and compaction. The command `aitwin migrate NEW.vault` copies a release 0.1 vault into the new format. Select it with `aitwin --vault NEW.vault journey ...`. [Format compatibility and measured costs](storage.md)

## Evaluate the workflow

```sh
uv run --locked python scripts/evaluate_workflow.py --check
```

The experiment runs two simulated days using ordinary CLI commands and actual image and audio encoders. It exercises source correction, different activities, transfer to a new recording, generation, permission withdrawal and a fresh vault session. The result tests prescribed software behavior. Participant relevance, delayed recall, review burden and bystander control require field measurements. [Evaluation data](workflow-evaluation.md) · [Participant study instrument](study.md)

## Run the complete pretrained pipeline

A second instrument takes a public dog photograph, a mirrored copy and an unrelated public speech recording. It constructs two synthetic episodes. One pairs the photograph with spoken digits. The other includes an invented note about a woodland stream. SmolVLM captions the images, Vosk transcribes the clip and MiniLM retrieves the episodes. The script reviews both, records an activity comparison, and exports a scene through the four-step Klein model. It then withdraws the chosen source and reopens the vault to verify that the dependent decision has disappeared.

```sh
uv sync --locked --python 3.12 --extra sense --extra semantic --extra caption --extra generation
uv run --no-sync python scripts/prepare_models.py --dest .models fixtures speech semantic
uv run --no-sync python scripts/prepare_neural.py caption .models/caption
uv run --no-sync python scripts/prepare_neural.py klein .models/klein
uv run --no-sync python scripts/verify_sensor_journey.py .models .models/caption .research-output/sensor-journey --klein .models/klein --device cuda
```

On an RTX 5090 the released example used 144 prompt tokens and both source IDs. The preferred source's weight was 0.5974. After withdrawal, the next query returned just the other source and zero dependent choices. Python-level DNS and socket connection attempts were zero during this exercise. The generated white dog beside a stream combines the image description with the invented note. Its appearance and background illustrate why generated scenes need a distinct label in recall studies. [Generated image](../examples/sensor-journey/generated.png) · [Source trace and output digest](../examples/sensor-journey/report.json)
