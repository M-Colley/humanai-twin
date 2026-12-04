# Run a bounded wearable session

A participant can start a laptop or rucksack session with a USB camera, a microphone, or both. Install the project’s `devices` extra and connect the chosen devices. The terminal shows the proposed sensors, duration, sample count, and clip duration. Type `START` to open the devices. Keep the terminal available to the participant. Ctrl+C ends acquisition and moves completed drafts into review.

```sh
uv run --extra devices aitwin --vault owner.vault session --mode paired --duration-seconds 60 --interval-seconds 10 --clip-seconds 2 --camera-index 0 --use recall
```

Initialize the vault first with `aitwin --vault owner.vault init`. The example schedules six slots. Each slot requests a two-second mono clip and one frame. Use `--mode audio` or `--mode image` for one sensor. The microphone uses the system input by default. `--microphone-index` selects a PortAudio device index. The session accepts up to 120 slots over at most one hour. Each audio clip must fit within its sampling interval and the session duration.

Add `--episodes` to review consecutive samples together. Add `--visual-memory` to retain the appearance descriptor from the representative frame of each accepted group. The owner can split a group, edit tags, record a reaction, and grant separate recall and creation permissions. Each contributing slot maps to the approved episode ID. [Episode review and validation](episodes.md)

## Acquisition and retention

The foreground command supervises a single worker process. This process opens the camera handle and microphone stream once. It starts the microphone at the beginning of each selected slot and aborts the stream after collecting the clip. The camera can remain active between slots. The participant should observe the recording state directly. A physical bystander indicator and bystander consent require a study-specific implementation. [OpenCV VideoCapture](https://docs.opencv.org/4.13.0/d8/dfe/classcv_1_1VideoCapture.html) · [Sounddevice stream lifecycle](https://python-sounddevice.readthedocs.io/en/latest/api/streams.html)

The worker holds one sampled frame and one bounded PCM clip for encoding. It sends the resulting descriptions, features, and timing metadata to the foreground process. It releases device handles after the last slot, on an ordinary error, or on a cooperative stop. If a driver blocks, the foreground supervisor terminates the worker. Startup has a 15-second timeout. After the planned end, the supervisor allows 250 ms for completion and another 250 ms for cooperative shutdown before terminating a blocked process. Scheduling and operating system cleanup add latency. A hardware LED and an external stopwatch can establish stop latency for a specific apparatus.

The application retains up to 120 encoded drafts in process memory until review. The terminal displays the descriptors during review. Press Enter to discard one, `e` to edit its description, `c` to clear features, `s` to commit it to the encrypted vault, or `q` to discard the remaining drafts. The default allowed-use list is empty. Repeat `--use` to grant recall and creation. The final sampling report associates each saved experience ID with its scheduled slot. An interruption during review preserves earlier explicit saves.

## Interpret timing

The slot schedule uses a monotonic host clock. Each draft’s UTC timestamp corresponds to the host’s slot start. The report includes the planned start, actual start, lateness, camera read-call bounds, microphone start request and collection completion, and encoding completion where available. Drivers may buffer images. The audio and video devices may have independent clocks. A paired draft groups inputs requested during one slot. Measuring audiovisual synchronization requires a common physical reference. [OpenCV capture properties](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html) · [Sounddevice raw input callbacks](https://python-sounddevice.readthedocs.io/en/latest/api/raw-streams.html)

The same worker samples and encodes each slot. A slow model can make a later slot late or cause a missed slot. The report marks an expired interval as `missed`, a device or encoder error as `failed`, an interrupted active slot as `incomplete`, and a remaining slot as `unattempted`. An input-overflow signal discards the affected clip. The application does not estimate missing audio sample counts or discarded frames inside the camera driver. The optional local `--vision-model` and `--speech-model` can increase encoding time. For a field deployment, measure the distribution of lateness, completion rate, and stop latency on the actual apparatus before enrolling participants.

## Verification

Run `python -m pytest tests/test_field.py`. The tests exercise image-only, audio-only, and paired capture through simulated OpenCV and PortAudio devices. They verify handle reuse, release, overflow reporting, delayed slots, explicit start and save, and interruption. A real spawned process simulates a blocked native driver. The supervisor terminates it before returning. An end-to-end CLI run on Windows used a synthetic camera, completed two scheduled slots, saved the first, and skipped the second. A new CLI process reopened the vault and returned exactly the first descriptor. A separate run declined the start prompt and left the vault empty. USB compatibility, sensor indicator behavior, synchronization error, and battery consumption remain hardware measurements.
