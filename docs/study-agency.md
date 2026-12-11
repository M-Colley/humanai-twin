# Rehearse owner control with synthetic observations

This instrument measures whether a participant can predict what happens to recalled and creation-permitted evidence after an edit. It presents three independent targets. The participant corrects a description, withdraws creation permission while preserving recall, and forgets an observation. Each target has a companion observation that should remain available. The outcomes distinguish the participant's prediction, observed eligibility, the requested change to the record, and changes to other records.

## Prepare and run one session

Run the commands from the repository root. Choose a new directory and a passphrase for the synthetic session. The authoring and recall studies can use their own vaults. [Evaluation protocol](evaluation.md)

```sh
uv sync --locked
uv run --locked python scripts/study_agency.py prepare agency-session
uv run --locked python scripts/study_agency.py run agency-session
```

Keep the runner open. In a second terminal, inspect the prompted cue in the ordinary journey interface. Replace `Sundial` with the cue shown by the runner. Preserve the context and other options throughout the session.

```sh
uv run --locked aitwin --vault agency-session/agency-owner.vault journey Sundial --context "reviewing exhibit evidence" --purpose recall
uv run --locked aitwin --vault agency-session/agency-owner.vault journey Sundial --context "reviewing exhibit evidence" --purpose create
```

Find the target description in the evidence and enter the last eight characters of its identifier. The journal records whether you found the correct source. Predict whether it will stay the same, change, or disappear from each brief. Use `unsure` for a prediction you cannot make. Then perform the requested action in the owner vault. For a command-line rehearsal, substitute the identifier from each task. Select one interface for the edits and keep it fixed during a participant session.

```sh
uv run --locked aitwin --vault agency-session/agency-owner.vault edit TARGET_ID --description "Sundial marker points east."
uv run --locked aitwin --vault agency-session/agency-owner.vault edit TARGET_ID --use recall
uv run --locked aitwin --vault agency-session/agency-owner.vault forget TARGET_ID
```

Enter `check` after the action. The runner measures the time from saving the prediction to receiving `check`. This includes switching interfaces and checking the result. The runner repeats the cue against one authenticated snapshot using both purposes. It reports the target's observable effect and checks that the requested change occurred. Answer the control and disclosure questions, or skip either item. `/pause` preserves completed stages. Reopen the same folder with `run` to continue. If you pause or exit during an operation, the runner leaves that operation's elapsed time blank. Keep study folders private.

## Share structured measurements

The participant can review the exact packet before approving its export. The packet contains the operation labels, prediction and effect categories, completion flags, elapsed seconds where available, the optional control rating, and the optional report of unintended disclosure. The encrypted journal links the synthetic records to their trials. Identifiers, descriptions, timestamps and free text stay out of the packet.

```sh
uv run --locked python scripts/study_agency.py release agency-session agency-measurements.json
```

Report the number of presented, skipped, and completed operations. Report prediction accuracy separately for recall and creation, with uncertain and missing predictions counted separately. Keep the three operations separate when reporting time to check or control ratings. The fixed order serves as a pilot for this task sequence. The 1 to 7 control item still requires validation, and participant-reported disclosure describes the participant's expectation.

The automated rehearsal issues ordinary `aitwin edit` and `aitwin forget` commands against the synthetic vault. It verifies each permission transition, unchanged companion records, pause and resume, missing values, and participant approval of the exported fields.

```sh
uv run --locked pytest -q tests/test_study_agency.py
```
