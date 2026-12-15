# HumanAI Twin

HumanAI Twin is a local research toolkit for testing whether a person's experiences can improve memory retrieval and shape generated images. An owner reviews a sensory observation, records a reaction, and decides whether the observation can contribute to recall or creation. Each generated brief cites the observations it used. The owner can inspect, correct, restrict, back up or forget each experience.

[Download the interactive walkthrough](https://github.com/M-Colley/humanai-coordination/releases/download/v0.9.0/humanai-walkthrough.html) and open it locally. Compare two owners' forest images, change a household's travel costs, check the signatures on an altered offer and decide whether an agent may reuse a previous outcome. The walkthrough includes synthetic data and works offline. The signature exercise needs a browser with Web Crypto Ed25519 support.

## What should the Twin learn when your preferences change?

[Try the forest exercise](docs/preference-review.md) with `uv run --locked python scripts/review_forest.py --desktop` from this checkout. One synthetic owner chose autumn nine times and then winter three times. Compare what the Twin would select for the same forest stream. Keep the full history or start from the last three choices. Undo the decision in **Library**. The example uses a disposable vault.

[Run the group purchase in the same vault](docs/preference-review.md#what-happens-when-a-receipt-arrives-during-review). Three households negotiate a diaper pickup with two shops. The receipt invalidates a pending confirmation. The owner can review the change again. The purchase stays out of creative learning.

## Remember an intention when a familiar situation returns

A household member may want to return a library book the next time they recognize the entrance and its distinctive chime. The owner can teach the Twin a sight, a sound or a combination. They can also add examples of similar situations where the reminder should stay quiet. A cue check leaves the vault unchanged. The owner can test an example, inspect a missed reminder and revise it in place. Changing any linked observation removes the reminder.

[Try the offline experiment](https://github.com/M-Colley/humanai-twin/releases/download/v0.27.0/reminder-lab.html) or [follow the owner workflow](docs/reminders.md). In the controlled exercise, one example produced 24 false alerts across 50 pairs. Two exceptions reduced that count to six and introduced six misses. Adding two variations recovered four of those misses and produced two additional false alerts. The synthetic exercise tests recognition. Measuring how often people complete intended tasks requires a field study.

## Follow one experience through the system

A participant can sample a walk, group synchronized observations into episodes, correct a caption, report a reaction and approve specific uses. Later they can ask what happened around an event, compare two sources for a named activity, and generate a new image from the resulting mixture of memories. Changing a source removes the decisions that depended on it. An export checks consent again after inference. The desktop app and the `journey` command use the same activity model. [Walkthrough and example manifest](docs/journey.md)

Start recall with a local photo or sound when it is difficult to describe an experience in words. Image and sound cues can also select approved evidence for creation. [Search with media](docs/sensory-cues.md)

Run the controlled two-day experiment from a checkout with `uv run --locked python scripts/evaluate_workflow.py --check`. Six synthetic owners encounter the same visual patterns and teach opposing choices. New recordings arrive the next day. The script measures transfer, renders the outputs, withdraws a lesson and checks the regenerated pixels. It creates its own PNG and WAV inputs and closes and reopens real encrypted vaults. [Experiment, results and interpretation](docs/workflow-evaluation.md)

Run a matched authoring study with two timed briefs, editable prompts, owner-selected final images and blind judging. Owners release only the final images they approve. Study staff assemble judge packets without opening the owner vaults. [Authoring protocol and rehearsal](docs/study-authoring.md)

For a within-owner comparison, run `aitwin contrast` on an owner's vault. It renders the same cue twice and holds the approved memories, generator and seed fixed. A private key identifies which of the two randomly labelled images used learned feedback. [Blinded comparison walkthrough](docs/journey.md#compare-what-feedback-changed-for-one-owner)

When a recording has many similar samples, the owner can group nearby repeats in recall. The highest-ranked sample represents each group, leaving space to surface distinct encounters. [Recall command and reproduction](docs/journey.md#recall-distinct-encounters-from-densely-sampled-periods)

Owners can preview and withdraw a recording interval after review. The transaction can remove one permission or forget the selected observations. [Interval withdrawal](docs/privacy.md#withdraw-an-interval-after-review)

An owner can transfer an authenticated copy under a new passphrase, including the approved memories, learned choices and replay provenance. [Portable vault](docs/privacy.md#copy-a-vault-under-a-new-passphrase)

MiniLM can reuse encrypted document vectors when the owner reopens the vault. A source correction or withdrawal invalidates the affected pages before the next fit. [Local semantic retrieval](docs/model.md#local-semantic-retrieval)

An owner can approve coarse sound bands during capture. A later choice can use those bands to favor relevant experiences for recall or to change the mix of visual evidence for an image. [Sound-based choices and owner controls](docs/audio-memory.md)

An owner can reset learned choices for one activity and purpose when their preference changes. Earlier choices remain inspectable and apply to historical queries before the reset. [Reset, review, and undo](docs/preference-reset.md)

## Coordinate a household need

An owner chooses which stock counts a household agent may use. [HumanAI Coordination](https://github.com/M-Colley/humanai-coordination) checks recall permissions and estimates when supplies will run low. The coordinator receives a signed quantity, reference price and spending limit. The stock notes stay in the local vault. [Select encrypted stock notes](https://github.com/M-Colley/humanai-coordination/blob/v0.9.0/docs/twin.md)

Run the commands from this Twin checkout with Git, [uv](https://docs.astral.sh/uv/) and Python 3.12. They create a separate checkout with its own dependencies. The first exercise runs a local Django Oscar store. Three synthetic households negotiate a shared pickup. Each agent checks its own charge, both group totals and every approval. The shop checks all three signatures before holding 72 units. It confirms collection of 66 and releases six. [Recorded results](https://github.com/M-Colley/humanai-coordination/blob/v0.9.0/research/oscar-consent.json)

```sh
cd ..
git clone --branch v0.9.0 --depth 1 https://github.com/M-Colley/humanai-coordination.git
cd humanai-coordination
uv run --python 3.12 --locked --all-groups python scripts/verify_oscar.py --unanimous --check
uv run --python 3.12 --locked --group twin humanai-practice --pickup --twin --pool --choose-counts --unanimous
```

The second exercise opens a Tk window with a disposable vault. Choose **Scan counts**, **Select all** and **Use selected counts**. Join the group and review the alternative pickup. Set your additional expense to zero, refresh the forecast and join the revised round. The agents divide 90p into charges of 30p, 18p and 42p. With up to six missing units each household would save at least 6p before personal expenses. Try entering 6p in personal expenses. The projected minimum falls to zero and the agent withholds approval. Set the expense back to zero to approve. Check the receipt and record the outcome.

The fixed invitation shares each participant's public key with the group and shop. Participants need to verify the invitation independently. A coordinator could still hide a later withdrawal or a better offer. [Approval checks and limitations](https://github.com/M-Colley/humanai-coordination/blob/v0.9.0/docs/consent.md)

To test how a reported cost changes the next decision, run `uv run --python 3.12 --locked --group twin python scripts/verify_followup.py --check` in the Coordination checkout. In this separate scenario the trip cost 90p instead of the expected 30p. Using that outcome lowers one household's price limit from 27p to 25p. Withdrawing recall permission blocks reuse of the outcome. [Second order and measured limits](https://github.com/M-Colley/humanai-coordination/blob/v0.9.0/research/followup.json)

## One cue, two owners

Both synthetic owners received the cue “Generate a photograph of a stream in a forest.” Both saw the same two training images with the same caption. Rowan chose the autumn scene for the activity “illustrating my walks.” Linden chose the winter scene. The next day, each model ranked two new variants with equal base relevance. The learned choice selected a different source for each owner. The same local FLUX.2 Klein checkpoint and seed 23 produced the two images below. [Inputs, decisions and generation traces](examples/personal-forest/report.json) · [Reproduce the example](docs/neural.md)

| Rowan | Linden |
| --- | --- |
| ![Generated stream between autumn birches and ochre stones](examples/personal-forest/rowan.png) | ![Generated stream between snow-covered pine trees in blue shade](examples/personal-forest/linden.png) |

The small offline demo uses the original procedural renderer and requires the base installation. Its source records show which observation supplied each visual control. [Procedural comparison](examples/forest-stream/evidence.json)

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

Open **Field session** to collect a bounded session from local sensors, paired Aria glasses, or an Aria recording. Prepare the public stop control, then start sampling. Review or discard completed drafts in the same vault. [Field capture and review](docs/field.md#capture-and-review-in-the-desktop)

Owners can mark how a moment felt while using live sensors. The matching completed sample carries that mark into private review for approval, correction, or discard. [Mark a reaction](docs/field.md#mark-a-reaction-during-live-sampling)

The desktop Library shows up to 100 records per page, starting with the most recently saved. Use **Go to page** to jump through the history or **Review by ID** to open a record cited in recall or creation. [Library review workflow](docs/journey.md#review-an-older-record)

For a terminal demonstration, the following commands use synthetic text. Each command prompts for the passphrase. Omitting the note or query argument opens an input prompt, which keeps its text out of shell history.

```shell
uv run aitwin init
uv run aitwin note "I followed a forest stream through autumn birches." --reaction positive --tag birch --tag autumn --use recall --use create
uv run aitwin recall "What do I remember about the stream?"
uv run aitwin draw "a stream in a forest" --output my-forest.png
uv run aitwin list
```

The default vault lives in the user's local application data directory. Pass `--vault PATH` before the command to select another file. Replace `ID` below with the identifier returned by `note` or `list`. New observations start with both model uses disabled. An encrypted backup opens with the same passphrase and preserves record IDs.

Use `--before 2026-01-15T00:00:00Z` to bound when experiences occurred. Add `--known-before 2026-01-15T00:00:00Z` to bound when the current record versions became available to the vault. The two filters can run together before retrieval or generation. Use `--since` and `--modality` to select a period or input. The `timeline` command lists recall-permitted observations in event order. Current permissions and withdrawals still apply. [Dual-clock rehearsal](docs/evaluation.md#rehearse-a-dual-clock-comparison)

```shell
uv run aitwin edit ID --description "The forest stream was lined with pines." --tag pine --use recall
uv run aitwin show ID
uv run aitwin backup portable.vault
uv run aitwin forget ID
```

## What researchers can run

| Question | Implementation and evidence |
| --- | --- |
| What can the system capture? | Notes, pictures, PCM WAV, paired field samples, and Aria Gen 2 RGB and microphone callbacks. Local SqueezeNet, SmolVLM and Vosk suggest labels, captions and transcripts. The owner can approve a compact representation of appearance for later synthesis. [Field sessions](docs/field.md#use-aria-gen-2-callbacks) · [Sensing models](docs/models.md) · [Aria importer](docs/aria.md) |
| What changes with the owner? | Each permitted corpus determines its own TF-IDF vocabulary and term weights. Explicit positive and negative reactions fit a signed preference profile that can rerank an unrated observation. Optional MiniLM embeddings support paraphrase retrieval. A record's permissions apply before fitting. [Model and Python API](docs/model.md) |
| How does a memory change a generated image? | An activity-specific choice changes the weights of relevant observations. The visual model samples a new image from their color and spatial statistics. Local FLUX.2 Klein takes that guide, the request and approved descriptions, and generates a scene. The trace identifies the guide sources and conditioning text. The earlier forest renderer and FLUX.1 path remain available for comparison. [Visual representation](docs/visual-memory.md) · [Neural generator and intervention](docs/neural.md) |
| What can a participant control? | Record creation, description, tags, reaction, stored features, model uses, deletion, vault locking and encrypted backup. Changing permissions rebuilds the model from eligible records on the next application query. [Data lifecycle and threat model](docs/privacy.md) |
| What can we measure? | A versioned synthetic corpus, ranking ablations, difficult negative queries, owner isolation, incremental arrival, permission withdrawal, forgetting and matched image pairs. The HCI protocol covers delayed recall, personal relevance and agency. [Evaluation](docs/evaluation.md) |

## Verification

Field researchers can start a time-limited laptop or rucksack session, review the timing report and save drafts after the sensors stop. With `--recover-devices`, the owner can type `RECONNECT` after a device failure to continue the original schedule. Completed drafts remain in memory for review. Add `--bystander-control` to give people nearby a separate window where they can stop acquisition, prevent reconnection and discard all pending drafts. For an existing Aria recording, the importer uses each sampled frame's device timestamp and a supplied wall-clock anchor. Reimporting the same covered segment preserves its saved IDs and permissions. [Field collection](docs/field.md) · [Glasses recording import](docs/aria.md)

With calibrated Gen 2 gaze estimates, the twin can summarize the appearance of a region around where the wearer looked. The owner can review and remove that feature independently. Approved regions can guide later image-cue recall and personalized image creation. A blinded study can vary appearance while keeping the observations and generation settings fixed. [Gaze-guided appearance](docs/gaze-memory.md) · [Matched gaze study](docs/gaze-study.md)

The study instrument prepares counterbalanced assignments and scoring materials for testing delayed recall. The analysis reports participant-level differences and the number of usable paired observations. [Study instrument](docs/study.md)

```shell
uv run pytest -q
uv run python scripts/evaluate.py --details
uv run python scripts/benchmark_scale.py --sizes 100 1000
uv build
```

The software has no account or hosted inference endpoint. Installing dependencies and provisioning public checkpoints require network access. Model verification can run with Python networking blocked. Keep participant data and personal vaults outside the public repository. The MIT license covers this source code and the included synthetic examples. Each external model, dataset and SDK retains its own terms. [License](LICENSE) · [Model artifacts](docs/models.md)

## What remains open

The encrypted vault handled 65,536 synthetic records across 32 acquisition sessions with corrections and deletion. A controlled two-day replay tests how one activity-specific choice affects later retrieval and image generation. Lifelong use still needs multi-year measurements of memory growth, query latency and preference changes in the field. A glasses study must also measure battery life, temperature, recovery after physical disconnection, and whether bystanders can see and use the stop control in time. Cognitive and creative benefits require participant evidence. [Vault benchmark](docs/storage.md) · [Workflow experiment](docs/workflow-evaluation.md) · [Research evidence and outstanding experiments](docs/landscape.md) · [Evaluation protocol](docs/evaluation.md)
