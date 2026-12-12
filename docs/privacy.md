# Ownership, capture and deletion

## Where data goes

| Stage | Data and control |
| --- | --- |
| Capture | The owner chooses a source. A device action takes one frame or a bounded audio clip. The VRS importer samples a bounded set of frames. The capture functions process media in memory. Imported originals remain at the source location. |
| Review | The application displays the proposed description and features. The owner can correct uncertain classifier candidates and speech, remove features, record a reaction and choose permitted uses. A participant can discard a draft. The desktop holds unsaved drafts in process memory. |
| Storage | A SQLite database holds AES-256-GCM ciphertext. A per-vault salt and scrypt with N = 131072, r = 8 and p = 1 derive the key. Each encryption receives a random nonce. An authenticated inventory links each UUID and its insertion order to the sealed record. SQLite transactions group the inventory and record changes. |
| Learning | Each purpose gets a separate in-memory index of its permitted descriptions, tags and feedback. Selecting the optional MiniLM encoder lets a format 2 vault retain encrypted vectors of eligible descriptions and tags. A reviewed sound summary can affect activity-specific choices. Query vectors, rankings and fitted preferences stay in memory. |
| Output | An owner can inspect cited text and produce a PNG. The displayed brief and CLI JSON can disclose personal text. A generated image may reveal recognizable details. A recipient can keep an exported copy. |
| Correction and withdrawal | Edits preserve the record ID. Future CLI and desktop queries rebuild from the current vault. Revoking creation permission removes the record from creation training, eligibility and prompts. Forgetting removes it from the active records. Existing backups, external source files, exported outputs and caller-held snapshots have independent lifetimes. |
| Backup | The backup command uses SQLite's consistent snapshot API and creates a new encrypted file. Record IDs, passphrase and previously granted permissions travel with that snapshot. Restore by opening the backup as a vault. |
| Transfer | Rekeying authenticates the source and creates a vault encrypted with a fresh salt and the chosen passphrase. Observation IDs, consent grants, activity comparisons and replay provenance travel with the copy. |

A personal model here consists of the owner's encrypted observations, purpose grants and reactions plus the public learning rule. The owner can reproduce the fitted model by opening the vault on another machine with the same software and optional encoder revision. A backup of the vault transfers the personal training state. The optional pretrained models can be provisioned separately.

The vault encrypts the timestamp for each current record version and authenticates it against that record. A later edit or withdrawal removes the corresponding timestamp. Copies made by backup, compaction, or rekeying retain the timestamps for the current records they contain. The optional knowledge cutoff uses these timestamps to select evidence. [Knowledge cutoff](model.md#fit-from-evidence-saved-before-a-date)

During a live desktop session, an owner can mark a reaction on the private screen. The pending mark and its host-clock value live in memory. Approval can keep the label, sample number, and relative offset in the encrypted observation. The public stop window receives the sensor mode and phase. [Live reaction workflow](field.md#mark-a-reaction-during-live-sampling)

An image or sound search cue becomes an in-memory summary. The vault supplies the approved observations for matching. Clearing the cue or locking the desktop releases the summary. The source file stays at its original location. [Image and sound cues](sensory-cues.md)

An optional Aria gaze estimate and RGB frame can produce color and texture statistics of the estimated gaze region. The application keeps the estimate and crop in memory during encoding. Approval can retain the statistics alongside whole-frame features. The owner can remove the gaze region independently in review or after saving it. The original recording stays at its source. [Gaze-guided appearance](gaze-memory.md)

## Copy a vault under a new passphrase

Use the desktop action **Copy with a new passphrase** or run the following command. Open your current vault, then enter and repeat the passphrase for the new file. Choose a different passphrase when replacing an exposed one.

```sh
uv run aitwin --vault owner.vault rekey portable.vault
uv run aitwin --vault portable.vault list
```

The command verifies the contents from one source snapshot and re-encrypts the records and inventory into a new file. The original and older backups keep their original credentials and copies of the observations. A later withdrawal applies to the vault where you confirm it. The owner who receives the new copy can recall, create, replay and withdraw using the same record IDs. Install any selected local encoder or generator on the destination device as needed.

For scripted rehearsal, `--password-stdin` reads the current passphrase, new passphrase and repeated new passphrase as three separate lines. Pass those values through a private input stream. The receipt contains the destination path.

Run `uv run --locked python scripts/verify_rekey.py` to reproduce a synthetic transfer. The new copy recognized replays of both audiovisual observations and generated the same PNG with the recorded choice, cue and seed. A creation withdrawal in the new vault removed its dependent choice and preserved both recall grants. The original and backup still generated the same image. [Verification results](../research/rekey-results.json)

## Withdraw an interval after review

In the desktop, open **Library → Withdraw interval**. Enter the start and end with UTC offsets and choose whether to withdraw a permission or forget the observations. Select **Preview withdrawal** to review the affected records and comparison count. **Inspect selected** shows the record and its saved timing. To withdraw an observation marked **Needs review**, select it and explicitly include it. Apply the reviewed action when ready. A vault change clears the preview and requires a fresh one.

For protection against future replay, choose **Keep matching recordings out of future replays** when forgetting an interval. The preview marks observations without a saved source range. For a single observation, open **Library → Experiences**, select it and choose **Forget and block…**. Use **Library → Replay protections** to inspect or lift a selected protection. Lifting leaves the forgotten record erased.

Use `withdraw` when a participant wants to remove multiple observations from a defined time interval. Choose `--revoke create`, `--revoke recall` or `--forget`. The first command returns a preview with observation IDs, recorded times, current permissions and the IDs of dependent activity comparisons. It makes no changes. Use `aitwin --vault owner.vault show ID` to inspect a specific observation before deciding.

```sh
uv run aitwin --vault owner.vault withdraw --since 2026-01-07T12:00:00Z --before 2026-01-07T13:00:00Z --revoke create
uv run aitwin --vault owner.vault withdraw --since 2026-01-07T12:00:00Z --before 2026-01-07T13:00:00Z --revoke create --confirm TOKEN_FROM_PREVIEW
```

Both clock boundaries require a UTC offset. The interval includes its start and excludes its end. A saved group with a known end is selected if any of its recorded span overlaps the interval. A group's final sample counts. For a native Aria import with saved coverage, the span includes complete microphone audio beyond the final RGB frame. The operation applies to the entire observation because the vault stores an approved group as one record. Other individual captures use their stored event time. [Native recording coverage](aria.md#resume-review-without-duplicating-an-experience)

If a group or Aria microphone observation starts before the interval and its end is unavailable, the preview lists it under `uncertain`. Missing or invalid start times also appear there. Live Aria sessions anchored to the host receipt of the first RGB frame have unmeasured transport and processing delay. The preview marks those observations uncertain even when their estimated span sits outside the interval. Inspect these entries individually. To include one, repeat the preview with `--include ID` and retain the same argument when confirming. The receipt lists any unresolved IDs. If the vault changes, generate a fresh preview. Confirmation binds to the vault file, revision, interval, action and selected IDs.

Revoking a grant keeps the observation and its other permission. Forgetting deletes the observation from the active vault. Both operations remove comparisons that depended on a changed observation, including comparisons made for another purpose. One transaction commits the whole selection. Future queries use the revised evidence. Original recordings, earlier exports and independent backups each have their own retention controls.

Use `--block-replay` with `--forget` when the selected source material should stay out of future replays in this vault. The preview lists the ranges it can protect and the selected observations without a saved source range. For each supported observation, confirmation deletes the contents and keeps the old identifier, source fingerprints and inclusive range as encrypted protection metadata. The range includes the microphone tail when the approved Aria observation used it. Each protection applies to that full saved range. The operation still deletes any selected observation listed without protection.

```sh
uv run --locked aitwin --vault owner.vault withdraw --since 2026-01-07T12:00:00Z --before 2026-01-07T13:00:00Z --forget --block-replay
uv run --locked aitwin --vault owner.vault withdraw --since 2026-01-07T12:00:00Z --before 2026-01-07T13:00:00Z --forget --block-replay --confirm TOKEN_FROM_PREVIEW
```

An Aria block applies to a byte-identical recording, including a renamed copy or a recording read by the other Aria importer. Journey uses the original `--stream` and manifest slot numbers. Keep that name and the original slot order on retry. The importers skip protected samples before encoding new descriptors, keep original positions for grouping, and check the current protection again before displaying or saving pending material. A re-encoded recording or a new live capture uses a different identity. Existing backups retain the decisions made when they were copied. Backup, migration and rekeying of a protected vault carry its protections forward.

Use `replay-blocks list` to inspect the protected ranges and their IDs. To change one decision, preview `replay-blocks lift ID` and then confirm that preview. Lifting removes the protection metadata. It takes a new review to approve any later replay. Use a current HumanAI Twin version to open a vault that contains protections. [Storage and compatibility](storage.md)

```sh
uv run --locked aitwin --vault owner.vault replay-blocks list
uv run --locked aitwin --vault owner.vault replay-blocks lift BLOCK_ID
uv run --locked aitwin --vault owner.vault replay-blocks lift BLOCK_ID --confirm TOKEN_FROM_PREVIEW
```

An activity preference reset is a separate encrypted feedback record. Capture interval withdrawal targets observations. Use the Library or `aitwin forget RESET_ID` to remove an individual reset. For source privacy, withdraw the observation or its purpose grant. [Reset and undo controls](preference-reset.md)

Run `uv run --locked python scripts/verify_withdrawal.py` to reproduce a synthetic session with groups spanning both interval boundaries. The script opens fresh vault connections to test stale confirmation, each withdrawal action, recall and generated PNGs. Each action removed the two dependent comparisons and retained two unrelated comparisons. [Verification results](../research/withdrawal-results.json)

## Threat model

The field-session command acquires bounded samples in a separate local process. The participant selects devices and starts the session. The collector reports timing gaps and releases devices before the owner chooses which descriptors to keep. The application never writes field-session media to the vault. An edited record also carries an expected prior value into the write transaction. Another editor's changed permission causes a conflict and requires a fresh review.

The vault protects the content of a closed database against a reader who lacks its passphrase. Its encrypted inventory authenticates record modification, substitution and removal. The database reveals its approximate size and record count. The optional semantic cache also exposes which inventory pages contain cached vectors and how many vectors each contains. It encrypts the checkpoint identity, observation IDs and vector contents. An attacker with a copy can try passphrases offline. A complete rollback to an authentic older snapshot is indistinguishable from a deliberate restore. Use a strong unique passphrase and store backups according to the participant's retention choice. Recovery requires the passphrase.

The operating system, device drivers, selected model files and unlocked application form part of the trusted environment. An unlocked process holds plaintext. Other applications with sufficient privileges can inspect memory, capture the screen or copy files. Python and the operating system can retain memory pages, crash dumps, clipboard contents or temporary copies. SQLite secure deletion and model reconstruction do not prove forensic erasure on an SSD. Local file modes restrict access on POSIX systems. Windows vaults inherit permissions from the containing directory. A synchronized or shared storage directory can distribute encrypted files and plaintext exports.

An observation can contain another person's words, location or identity. A low-dimensional representation can still reveal sensitive information. The software has no way to establish bystander consent from a camera frame or derive someone's felt emotion from exposure. Reactions are owner reports. In field work, establish who may be recorded and how a participant can withdraw material involving them. A field session with `--bystander-control` gives people nearby a local stop button through acquisition and private review. Pressing it discards the pending session, including observations of other people. Earlier committed observations require withdrawal through the owner. The SDK importer reads already-recorded material. [Field procedure](field.md)

The optional sound summary records broad energy proportions and discards time order. Owners can inspect or remove the summary during review or later editing. Removing it also clears numeric sound distances from episode metadata. Text from optional transcription has its own review field. [Sound memory](audio-memory.md)

## Cost of long histories

The release 0.1 vault rewrites its complete inventory on every mutation. Release 0.2 authenticates bounded segments and updates the affected pages. At 4,096 individual appends, the two versions sealed 402,866,176 and 13,602,816 inventory bytes, respectively. A separate workload exercised reopening, editing, withdrawal, retry and compaction across 32 simulated sessions. [Storage measurements and method](storage.md)

MiniLM can reuse approved vectors after a restart. Correcting or withdrawing an observation removes the corresponding cached page in the same transaction and leaves other pages available. The next query checks current grants before accessing the cache and computes missing vectors from text still allowed for that fit. Locking the desktop clears the in-memory model. An encrypted backup retains any cached pages. Migration and rekeying create copies that rebuild their own cache on the next semantic fit. [Storage details](storage.md#reusing-a-model-snapshot)

Comparison records store the activity, purpose, winner and fingerprints of two sources. Correcting or withdrawing either source atomically removes the dependent comparison. An export checks the vault revision after generation. Published copies remain under the recipient's control. [Workflow](journey.md) · [Controlled withdrawal experiment](workflow-evaluation.md)
