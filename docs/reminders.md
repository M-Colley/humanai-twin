# Remember an intention at a familiar sight or sound

The owner can associate an intended action with a situation. For example, someone might want to return a borrowed book the next time they see a striped entrance and hear a particular chime. Event-based prospective memory includes intentions whose time and place may be unknown in advance. A survey and diary study by Brewer, Morris and Lindley documented a wider range of reminder needs than fixed schedules can capture. [How to Remember What to Remember](https://www.microsoft.com/en-us/research/publication/remember-remember-exploring-possibilities-digital-reminder-systems/)

The Twin checks an image, a sound or both against owner-selected examples. It can also check a bounded field session. Each alert is a suggestion. The software cannot know whether the action was appropriate or completed. It never contacts a person, makes a reservation or starts a purchase on a match.

## Explore the experiment

Download the [self-contained exercise](https://github.com/M-Colley/humanai-twin/releases/download/v0.27.0/reminder-lab.html) and open it in a browser. Choose **Correct a false alert**, then **Add two exceptions**. Try **Recover a missed visit** and add two more examples. Finally, compare the clear chime with the mimic. You can hear a difference that the saved band weights omit. Audio plays when you select play.

To rebuild the exercise locally, run the following commands from a [v0.27.0 checkout](https://github.com/M-Colley/humanai-twin/tree/v0.27.0) with [uv](https://docs.astral.sh/uv/) and Python 3.12. Choose new output paths. The experiment creates its own disposable encrypted vault. The stimuli directory receives the 26 generated PNG and WAV files.

```sh
uv run --locked python scripts/evaluate_intentions.py --check --stimuli reminder-samples
uv run --locked python scripts/reminder_lab.py --output reminder-lab.html
```

## Teach the Twin

1. Open `uv run --locked aitwin desktop`. Create or unlock a private vault outside version control and synchronized folders. Choose **Capture and review**. Enable the appropriate [image](visual-memory.md) or [sound](audio-memory.md) summary before choosing an example. Review the description and permit recall before saving. The command below can also create a paired example.
2. In **Library**, select the observation in **Experiences**. Switch to **Reminders** and choose **Use as trigger**. Repeat this process for other examples of the intended situation. Use **Use as exception** for situations where the Twin should stay quiet. Each source must have recall permission and the summaries for the selected channels.
3. Enter the action and choose **Image**, **Sound** or **Both together**. Optionally set a deadline with an explicit offset, such as `2030-05-20T09:00:00+02:00`. Choose **Preview**. The Twin replays each target against the exceptions. A warning identifies targets the current rule would suppress. Review the examples before saving.
4. Choose **Show saved**. Pick local media, then choose **Check cue**. A result identifies the best matching source. Use **Edit selected** to revise the task or its examples. **Save changes** preserves the reminder ID. **Done or cancel** removes the task and retains its source observations.

![Editing a reminder with a conflicting exception and an explicit deadline](reminders-edit.png)

![A private cue check shows the matched observation and its similarity score](reminders-match.png)

## Rehearse with the command line

Choose a new vault path in a private directory. Replace the sample paths below with absolute paths if needed. The first capture saves a paired example. Review the displayed summaries and enter `y` to save. Keep the returned observation ID.

```sh
uv run --locked aitwin --vault owner.vault init
uv run --locked aitwin --vault owner.vault capture --image reminder-samples/train.png --with-audio reminder-samples/train.wav --visual-memory --audio-memory --description "Library entrance" --use recall
uv run --locked aitwin --vault owner.vault remind set --target OBSERVATION_ID --mode paired --text "Return the library books"
```

Replace `OBSERVATION_ID` with the saved ID. Review the proposal, then repeat the last command with `--confirm PREVIEW_ID` using its exact `preview_id`. The returned ID identifies the reminder. For a real task, `--text-stdin` reads one line after the passphrase and avoids putting that text in command history. The preview, reminder list and matches still appear in terminal history.

```sh
uv run --locked aitwin --vault owner.vault remind list
uv run --locked aitwin --vault owner.vault remind check --image reminder-samples/near_decoy-0.png --audio reminder-samples/clear-0.wav
uv run --locked aitwin --vault owner.vault remind explain REMINDER_ID --image reminder-samples/near_decoy-0.png --audio reminder-samples/clear-0.wav
```

The marker on this sign is on the wrong side. A single positive example still produces an alert. Add an exception using a separately reviewed observation. Repeat the preview command with the confirmation ID to save the change.

```sh
uv run --locked aitwin --vault owner.vault capture --image reminder-samples/other.png --with-audio reminder-samples/train.wav --visual-memory --audio-memory --description "Another entrance" --use recall
uv run --locked aitwin --vault owner.vault remind set --replace REMINDER_ID --target OBSERVATION_ID --avoid EXCEPTION_ID --mode paired --text "Return the library books"
```

Repeat the check. Then try `clear-0.png` and `mimic-0.png` with the same sound. The correction suppresses the first false match. The mimic still triggers. `remind explain` shows the per-channel similarities, thresholds, competing examples and decision for the selected reminder. It omits the message. You can repeat `--target` and `--avoid` with up to 32 unique IDs each. The replacement supplies the entire new rule. A change to the vault invalidates an unconfirmed preview.

To finish, review `remind list` and use its revision with `uv run --locked aitwin --vault owner.vault remind finish REMINDER_ID --revision REVISION`. Expired reminders stay available for inspection until removal. A check at or after the deadline suppresses their alerts.

## Notice a match during a session

Prepare the [local devices](field.md) and agree on consent with everyone who may be recorded. Adding reminder checks to a live session requires a separate opt-in. The example samples a paired cue every ten seconds for one minute. It requires a display for the bystander control. The owner confirms the start.

```sh
uv run --locked --extra devices aitwin --vault owner.vault session --mode paired --duration-seconds 60 --interval-seconds 10 --clip-seconds 2 --visual-memory --audio-memory --check-reminders --bystander-control
```

A local device match can produce one generic notice per reminder during a session. People nearby can infer that a match occurred. Aria defers notices until the session stops and source checks pass. After capture, type `SHOW` to reveal still-authorized matches in the terminal or press Enter to skip. A later veto cannot retract anything already visible. Checks stop on a vault revision change. Review of the captured drafts remains a separate decision. Physical device latency, bystander comprehension and the effects of interruption require field evaluation.

## Evidence and interpretation

The [experiment](../scripts/evaluate_intentions.py) uses five reference episodes. Two sets of five new images and five new sounds produce 50 paired probes and 20 isolated probes. The intended pairing has the marker on the left and a tone between 230 and 300 Hz. Each arrangement has eight paired targets and 42 decoys. Each row below uses the same probes.

| Approved training examples | Correct alerts | False alerts | Misses | Correct silences |
| --- | ---: | ---: | ---: | ---: |
| One target | 8 | 24 | 0 | 18 |
| One target and two exceptions | 2 | 6 | 6 | 36 |
| Three targets and two exceptions | 6 | 8 | 2 | 34 |

The [full results](../research/intentions.json) include the isolated channels and every paired decision. The correction runs after the comparison. It tests replay of one observed error. A different tone can produce identical band weights. A visual summary can retain stripe appearance while losing the distinction between left and right. The exercise deliberately includes these confusions. The counts cannot estimate natural error rates or improvements in human memory.

The [matcher](../src/aitwin/intentions.py) uses nearest examples and the existing [sensory summaries](sensory-cues.md). The minimum cosine similarities are 0.88 for image and 0.82 for sound. For each channel that passes, the score is `(similarity - threshold) / (1 - threshold)`. The weaker channel determines a paired score. The channels must match the same stored episode. The best target must exceed the best eligible exception by more than 0.05. This margin is a design choice. The scores describe similarity and have no probability calibration.

## Control and retention

The vault stores the task text, optional expiry, mode and references to selected observations as a linked feedback record. Checking a local cue does not add the cue, filename, match or a completion log to the vault. The original file remains wherever the owner placed it. The desktop keeps the cue in memory until it is cleared or the workspace closes. Terminal output, old backups and copies outside the vault have separate lifetimes.

Changing a referenced source, including a negative example, removes its dependent reminders. This also happens when a grant changes. Interval withdrawal previews identify the affected reminders. Rekeying a vault copies the active rules. The new generic `list` omits the private message. `show` and `remind list` can display it. The older 0.26.1 generic `list` command displays all reminder fields. Treat terminal logs as sensitive.

The [field tests](../tests/test_field_intentions.py) use synthetic sensor workers. The [owner tests](../tests/test_intention_ui.py) exercise correction, confirmation and stale views. The [model tests](../tests/test_intentions.py) check temporal boundaries, cross-modal matching, source removal and read-only rehearsal.
