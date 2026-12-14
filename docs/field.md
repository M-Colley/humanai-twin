# Run a bounded wearable session

The command line can check incoming sensory summaries against [private reminders](reminders.md#notice-a-match-during-a-session). Start this feature explicitly with `--check-reminders`. A notice can reveal when a match occurs. Local device sessions can show a notice during capture. Aria sessions defer notices until shutdown and source checks.

## Capture and review in the desktop

Open **Field session** in an unlocked vault. Choose local sensors, an Aria recording, or paired Aria glasses. Set the session length, sample interval, and microphone clip length. Select any optional visual and sound summaries and enable grouping to review related samples together. Local camera and microphone capture require the `devices` extra. The Aria sources use the SDK and profile described below. The desktop can use the image and audio model directories already selected in **Capture and review**. [Local model setup](models.md)

Select **Prepare session**. Place the public stop window within reach before selecting **Start sampling**. **Stop and review** ends acquisition and keeps completed drafts for the owner. **Discard session**, locking the vault, or losing the public stop window retracts pending drafts. Any observation approved before a bystander stop retains its saved ID and can be withdrawn in the Library. [Withdrawal and replay protection](privacy.md#withdraw-an-interval-after-review)

Edit the suggested description and tags, report your reaction, and choose separately whether to allow recall and creation. **Clear descriptive features** retains capture timing. An optional sound summary can also be removed on its own. A grouped draft can be split at an original sample. The pieces reopen with their sampled descriptions and require separate approval. Both use permissions start unchecked. An unapproved draft exists only during the session.

### Mark a reaction during live sampling

On the owner screen, select **Positive**, **Neutral**, or **Negative** under **Reaction for review**. The controls appear once the live devices are ready. Use `1`, `2`, or `3` while a field control has keyboard focus. Reaction marks are available for local sensors and paired Aria glasses. A brief session may finish before an owner can mark it. Owners can also report a reaction while reviewing a draft.

The latest mark in a completed sample window appears on that sample in review. Each marked sample opens on its own so its reaction applies to that sample. Marks in gaps, late samples, or incomplete samples are discarded. The review shows the sample number and elapsed host time. It takes a separate **Save observation** to keep the label and a separate permission to use it for recall or creation. Changing the reaction or clearing descriptive features removes the in-session timing. Closing the vault, discarding the session, or a public stop erases pending marks with their drafts.

The local worker uses the actual host request start and the scheduled end of the sample. The Aria worker anchors the schedule to the first RGB receipt and starts each matching window at or after the receipt of that sample's RGB frame. The complete sample must reach the worker by the end of the window. The desktop and workers compare host performance counters. An Aria host receipt includes transport and decode delay. The saved offset locates the owner's self-report within that host window. Measure the hardware delay separately when the study needs device-time alignment. [Python performance counter](https://docs.python.org/3.11/library/time.html#time.perf_counter)

## Capture and review in the terminal

A participant can start a laptop or rucksack session with a USB camera, a microphone, or both. Install the project’s `devices` extra and connect the chosen devices. The terminal shows the proposed sensors, duration, sample count, and clip duration. Type `START` to open the devices. Ctrl+C in the owner's terminal ends acquisition and moves completed drafts into review.

```sh
uv run --extra devices aitwin --vault owner.vault session --mode paired --duration-seconds 60 --interval-seconds 10 --clip-seconds 2 --camera-index 0 --bystander-control --recover-devices --use recall
```

Initialize the vault first with `aitwin --vault owner.vault init`. The example schedules six slots. Each slot requests a two-second mono clip and one frame. Use `--mode audio` or `--mode image` for one sensor. The microphone uses the system input by default. `--microphone-index` selects a PortAudio device index. The session accepts up to 120 slots over at most one hour. Each audio clip must fit within its sampling interval and the session duration.

Add `--audio-memory` in audio or paired mode to propose broad sound-band summaries for clips of at least 100 ms. The session gives them the same review and bystander veto as its other draft features. [Sound memory](audio-memory.md)

Add `--episodes` to review consecutive samples together. Add `--visual-memory` to retain the appearance descriptor from the representative frame of each accepted group. The owner can split a group, edit tags, record a reaction, and grant separate recall and creation permissions. Each contributing slot maps to the approved episode ID. [Episode review and validation](episodes.md)

## Use Aria Gen 2 callbacks

The same session command can take paired Aria RGB and microphone callbacks. Use Python 3.11 and install Project Aria Client SDK 2.6.0 and Project Aria Tools 2.4.1 in the project environment. Both packages provide wheels for Linux x86-64 with glibc 2.34 or later and Apple Silicon with macOS 15 or later. Use `uv run --no-sync` for the SDK-dependent command. The independently paired USB device requires a streaming profile with RGB and microphone data and matching persistent host and device certificates. Check that the firmware profile enables only sensors covered by participant consent. Supply the selected microphone channel and its profile's sample rate. The command starts a local TLS receiver and asks the glasses to stream after `START`. [SDK wheels](https://pypi.org/project/projectaria-client-sdk/2.6.0/#files) · [Tools wheels](https://pypi.org/project/projectaria-tools/2.4.1/#files) · [Aria HTTP streaming and pairing](https://facebookresearch.github.io/projectaria_tools/gen2/ark/client-sdk/streaming)

```sh
uv sync --locked --python 3.11
uv pip install projectaria-client-sdk==2.6.0 projectaria-tools==2.4.1
uv run --no-sync aitwin --vault owner.vault session --mode paired --duration-seconds 30 --interval-seconds 5 --clip-seconds 1 --aria-serial SERIAL --aria-profile PROFILE --aria-cert-name CERTIFICATE_NAME --aria-rate 48000 --aria-channel 0 --bystander-control --use recall
```

For a rehearsal, replace the live device options with `--aria-replay recording.vrs --aria-first-frame-at 2026-01-02T09:00:00+01:00` and select the recording's microphone rate and channel. Use the known wall time of the first RGB frame. The SDK emits the recording through the same callbacks as live acquisition. Real-time pacing is the default. Unpaced replay with `--aria-replay-speed 0` is useful for small fixtures. The bounded buffers can discard frames and samples during faster replay. A reviewed range from a byte-identical copy shares the same durable identity as the completed-recording importer. [Native replay interface](https://facebookresearch.github.io/projectaria_tools/gen2/ark/client-sdk/python-sdk/replay-example) · [Recording import](aria.md)

Aria slots and clip boundaries use the RGB and per-sample microphone timestamps from the glasses. The worker copies bounded RGB frames and one channel of PCM in memory. It converts audio to mono PCM16 using the callback's declared sample scale. It admits a draft when the complete audio window fits in the scheduled slot. Gaps, muted audio and a delivery deadline can leave a slot empty. Keep some time between the end of the planned clip and the slot deadline for packet delivery. The worker sends encoded descriptors and timing only. The saved capture span includes the last microphone sample and remains available for withdrawal after clearing descriptive features.

Live UTC uses the host receipt of the first RGB callback by default. That anchor includes unmeasured transport and processing delay. The interval withdrawal preview lists observations with this anchor as uncertain, including when their estimated span sits outside the chosen interval. To supply an independently verified wall-clock anchor, pass `--aria-first-frame-at` and its matching `--aria-anchor-device-ns`. Relative alignment uses device timestamps in either case. Clearing descriptive features keeps the clock basis and the capture span. [Interval withdrawal](privacy.md#withdraw-an-interval-after-review)

Use one controller per headset during capture. The SDK reports the current stream and accepts a device-wide stop command. Startup checks the requested profile and USB interface. Shutdown checks the reported start time, profile and interface again. The report distinguishes confirmed device stop from host teardown. An unexplained change or unconfirmed device stop discards pending drafts and asks the owner to check the glasses. Physical stop latency, indicator behavior and clock error require measurement on the actual device. [SDK streaming and stop methods](https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/client-sdk/api)

Use an independent optical detector and trigger clock to measure the headset indicator after a stop. The lab verifier tracks physical indicator timing, device status, and the effect on the vault. [Field stop-rig procedure](aria-stop-rig.md)

## Give bystanders a stop control

The example opens a dedicated Tk window before the owner starts acquisition. Place the window on a screen people nearby can see and reach. Keep the terminal on the owner's screen because it displays private descriptions during review. Establish consent before acquisition. The button lets anyone stop this session without a vault passphrase.

Press the stop button during acquisition, reconnection or review to discard all pending drafts from the session. Closing the window also requests a stop. A stop prevents subsequent device restarts and saves in this session. An already admitted save can finish. The owner can use the saved record ID to withdraw that observation separately. If the owner's terminal is waiting for a response, pending descriptors can remain in its process memory until the prompt returns. Press Enter to release those drafts and finish the report. A description already printed to the owner can remain in terminal scrollback.

The public window receives the selected sensor mode and session phase. The vault, sensor content and pending descriptions stay with their respective processes. The mechanism depends on the operating system and the physical display. Test whether someone entering the recording area can identify the selected sensors, reach the stop control and understand what happens to an earlier save. Measure physical stop latency with the apparatus.

## Recover from a device failure

The example enables `--recover-devices`. A device failure, stalled read or unexpected sensor worker exit can leave time for another scheduled sample. The foreground command closes the previous worker and asks whether to reopen the selected inputs. Check that each device index or system default still identifies the camera or microphone the participant agreed to use. Type `RECONNECT` to reopen those inputs. Press Enter to finish acquisition and review the completed drafts. If an input has moved to another index, finish this session and select the new index when starting another.

Each new worker uses the original slot numbers, timestamps and end time. Slots that elapsed while the devices were stopped remain gaps in the timing report. The command keeps descriptors already delivered by earlier workers in foreground memory. Ctrl+C ends acquisition and leaves completed drafts available for review. A bystander stop or loss of the public panel discards every pending draft across all attempts. The owner must start a new session to acquire more samples after that stop.

## Acquisition and retention

The foreground command supervises a sensor worker. Each worker opens the selected camera handle and microphone stream once. It starts the microphone at the beginning of each selected slot and aborts the stream after collecting the clip. The camera can remain active between slots. A wearable deployment needs a visible recording indicator and a way for bystanders to reach the control. [OpenCV VideoCapture](https://docs.opencv.org/4.13.0/d8/dfe/classcv_1_1VideoCapture.html) · [Sounddevice stream lifecycle](https://python-sounddevice.readthedocs.io/en/latest/api/streams.html)

The worker holds one sampled frame and one bounded PCM clip for encoding. It sends the resulting descriptions, features, and timing metadata to the foreground process. It releases device handles after the last slot, on an ordinary error, or on a cooperative stop. If a driver blocks, the foreground supervisor terminates the worker. Startup has a 15-second timeout. After the planned end, the supervisor allows 250 ms for completion and another 250 ms for cooperative shutdown before terminating a blocked process. Scheduling and operating system cleanup add latency. A hardware LED and an external stopwatch can establish stop latency for a specific apparatus.

The application retains up to 120 encoded drafts in process memory until review. The terminal displays the descriptors during review. Press Enter to discard one, `e` to edit its description, `c` to clear features, `s` to commit it to the encrypted vault, or `q` to discard the remaining drafts. The default allowed-use list is empty. Repeat `--use` to grant recall and creation. The final sampling report associates each saved experience ID with its scheduled slot. Exiting or losing the foreground process ends access to unsaved drafts. Reopening the vault restores previously committed observations.

## Interpret timing

The slot schedule uses a monotonic host clock. Each draft’s UTC timestamp corresponds to the host’s slot start. The report includes the planned start, actual start, lateness, camera read-call bounds, microphone start request and collection completion, and encoding completion where available. Drivers may buffer images. The audio and video devices may have independent clocks. A paired draft groups inputs requested during one slot. Measuring audiovisual synchronization requires a common physical reference. [OpenCV capture properties](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html) · [Sounddevice raw input callbacks](https://python-sounddevice.readthedocs.io/en/latest/api/raw-streams.html)

The same worker samples and encodes each slot. A slow model can make a later slot late or cause a missed slot. The report marks an expired interval as `missed`, a device or encoder error as `failed`, an interrupted active slot as `incomplete`, and a remaining slot as `unattempted`. An input-overflow signal discards the affected clip. The application does not estimate missing audio sample counts or discarded frames inside the camera driver. The optional local `--vision-model` and `--speech-model` can increase encoding time. For a field deployment, measure the distribution of lateness, completion rate, and stop latency on the actual apparatus before enrolling participants.

An incomplete microphone clip expires at the end of its sampling interval. An inactive PortAudio stream also fails the current clip. Without `--recover-devices`, later slots can succeed if the same open device delivers samples again. A new session opens the selected devices again.

## Verification

The desktop tests exercise explicit start, owner stop, selective approval, public veto, and locking while a separate sensor worker runs. The Gen 2 callback job also drives the desktop with a pinned recording, approves a reviewed RGB and microphone draft, and blocks a renamed replay after withdrawal. [Repository verification](../.github/workflows/verify.yml)

The live reaction test drives the desktop with a spawned synthetic sensor worker. It checks a replacement mark, a mark in an incomplete slot, owner approval, veto, and provenance on reopening the vault. A second test approves positive and negative marks and checks the resulting image brief, PNG export, and creation withdrawal. A transfer test gives two synthetic owners opposing reactions and checks that the learned scores rank the corresponding tree first among equally relevant unrated observations from a later day. The callback tests check the host timing calculation with synthetic Aria packets. Live headset timing and the usability of marking during a real activity still need measurement.

Run `python -m pytest tests/test_field*.py` in a shell that expands file patterns, or `python -m pytest tests -k field` on any platform. The tests exercise image-only, audio-only and paired capture through simulated OpenCV and PortAudio devices. They cover incomplete audio, inactive streams, blocked reads, panel loss, owner-confirmed reopening, retraction during review and a stop racing an owner save. Reopening the encrypted vault checks what persisted. USB compatibility, sensor indicator behavior, synchronization error and battery consumption remain hardware measurements.

A Windows test installed the wheel, opened the actual Tk panel and passed one synthetic camera frame through the CLI. Closing the panel while the first save prompt was open, then answering `s`, produced zero records after the CLI reopened the vault. Leaving the panel open and answering `s` saved one recall-permitted observation. Both runs released the simulated device and exited their sensor and panel processes.

In a Windows test of v0.4.0, a simulated camera exited the worker during the second read of a three-slot session. The owner could review and save the first draft. Reopening the vault returned one record. A separate test killed the foreground CLI at the second review prompt after the first save. The reopened vault contained only the first record.

A Windows test installed the v0.5.0 wheel and used its Tk panel with a simulated camera. The first worker delivered one frame and failed at the 2.5-second slot. It exited before the reconnection prompt. Typing `RECONNECT` opened a second worker for the original 5-second slot. The owner saved both drafts and reopened the vault to verify both records. In a separate run, closing the panel at the reconnection prompt and then typing `RECONNECT` left the device closed. The pending draft was retracted and the reopened vault was empty. These slot times describe the test host and simulated device.

A separate regression terminates the foreground CLI while the synthetic camera waits inside a blocking read. The sensor worker monitors the foreground process and exits when it detects its death. On Windows, the worker process exited before the test released the read, and the reopened vault was empty. The simulated read releases Python's global interpreter lock, allowing the monitoring thread to run. Hardware tests must measure shutdown time with the actual driver and sensor.
