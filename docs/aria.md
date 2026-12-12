# Import RGB and microphone experiences from Project Aria

The `aria` command turns selected RGB frames and optional microphone clips from a local glasses recording into editable experience descriptions. It reads the participant’s VRS file on the computer and shows each descriptor before saving. The original recording remains at its source. The upstream SDK can print its path to the terminal. Each accepted descriptor enters the same encrypted vault as a desktop capture.

## Install the recording reader

Use a Python environment that includes HumanAI Twin and a compatible Project Aria Tools wheel. For Gen 2 recordings, use 2.4.1 on Linux or Apple Silicon macOS. For Gen 1 on Windows x64 with CPython 3.11 or 3.12, install 1.7.1. [2.4.1 distribution files](https://pypi.org/project/projectaria-tools/2.4.1/#files) · [1.7.1 distribution files](https://pypi.org/project/projectaria-tools/1.7.1/#files)

```sh
# Linux or Apple Silicon macOS, with a matching wheel
uv pip install projectaria-tools==2.4.1

# Windows x64, CPython 3.11 or 3.12
uv pip install projectaria-tools==1.7.1
```

## Review a bounded segment

Supply the known date, time, and UTC offset of the **first RGB frame**. Obtain this anchor from synchronized study instrumentation or a known event aligned to that frame. Device time describes the capture instant on the glasses’ clock. A correct wall time depends on the accuracy of the anchor. [Aria timestamp definitions](https://facebookresearch.github.io/projectaria_tools/docs/data_formats/aria_vrs/timestamps_in_aria_vrs) · [VRS provider bindings at release 2.4.1](https://github.com/facebookresearch/projectaria_tools/blob/e13fb966a443a7465b6fc0f68f7169bc0187a0b8/core/python/VrsDataProviderPyBind.h)

```sh
aitwin --vault owner.vault init
aitwin --vault owner.vault aria recording.vrs --first-frame-at 2026-01-02T09:00:00+01:00 --offset-seconds 30 --interval-seconds 10 --max-frames 6 --use recall
```

This example requests the first RGB frame at least 30 seconds after the anchor. The reader uses `TimeDomain.DEVICE_TIME` and `TimeQueryOptions.AFTER`. Each subsequent target is 10 seconds after the last returned frame. Missing frames increase the observed interval. The reader stops at the end of the RGB stream or after six drafts. It converts each returned capture offset into a UTC timestamp with microsecond precision. The feature `rgb_offset_ns` preserves the exact device-clock difference in nanoseconds. [Provider interface at release 1.7.1](https://github.com/facebookresearch/projectaria_tools/blob/6fd6c8a06ded9638c8848683da1ed81668b3f384/core/data_provider/VrsDataProvider.h) · [Aria sensor access](https://facebookresearch.github.io/projectaria_tools/docs/data_utilities/core_code_snippets/data_provider)

Press Enter to skip, `e` to edit the description, `c` to clear descriptive features, `s` to save, or `q` to stop. Clearing descriptors retains the capture span for interval withdrawal. The default permissions are empty. Repeat `--use` to grant recall and creation. The desktop library supports later corrections, permission changes, and deletion. Participant review should use a private terminal because the prompts display the descriptors.

The reader accepts decoded 8-bit RGB arrays and extracts colors. A local `--vision-model` directory enables the optional SqueezeNet classifier. Some recording profiles require debayering before they can supply RGB pixels. [Upstream image utilities](https://facebookresearch.github.io/projectaria_tools/docs/data_utilities/advanced_code_snippets/image_utilities)

Use measured reference intervals when a study needs a defensible UTC cutoff. A fitted alignment supplies wall times during import or native replay. It can also retime one already approved VRS observation after owner confirmation. [Recording clock alignment](aria-clock.md)

## Synchronized microphone clips and episode review

```sh
aitwin --vault owner.vault aria recording.vrs --first-frame-at 2026-01-02T09:00:00+01:00 --interval-seconds 5 --max-frames 30 --audio-seconds 2 --audio-channel 0 --episodes --visual-memory
```

The microphone option handles signed 32-bit little-endian PCM from Gen 1 and signed 16-bit samples decoded by Project Aria Tools 2.4.1 from Gen 2 VRS. The SDK decodes Opus audio before it reaches the importer. Select one microphone channel by its zero-based index. The importer accepts sample rates from 8 to 48 kHz. Each requested clip starts at the actual selected RGB capture time and spans at most the requested sampling interval or 30 seconds. The importer locates overlapping device-clock blocks and uses the recorded timestamp for each sample. It converts only the selected channel to mono PCM16 in memory. A complete clip supplies RMS level and optional local Vosk transcription with `--speech-model PATH`. The descriptors preserve the first and last microphone sample offsets relative to the first RGB frame. [SDK audio decoder at 2.4.1](https://github.com/facebookresearch/projectaria_tools/blob/e13fb966a443a7465b6fc0f68f7169bc0187a0b8/core/data_provider/players/AudioPlayer.cpp) · [Aria microphone data and channel layout](https://facebookresearch.github.io/projectaria_tools/docs/data_utilities/advanced_code_snippets/plotting_sensor_data)

The review labels a muted, discontinuous or uncovered window and retains the RGB draft. Missing sample timestamps also make audio coverage uncertain. Those windows contribute the RGB draft. The episode detector treats a change in available channels as a boundary. Each group retains one frame descriptor, its timing, the range of RGB offsets and the maximum measured within-group deviations. Participants may inspect the original encoded samples and split the group. Add `--episode-text-model PATH` to compare captions and transcripts with a local MiniLM model. [Episode review controls and evaluation](episodes.md)

Add `--audio-memory` with `--audio-seconds` to propose a coarse sound-band summary from complete microphone clips of at least 100 ms. Replay preserves the original descriptor and grants. [Sound memory](audio-memory.md)

Add `--gaze-memory` to propose color and texture statistics from a region selected by a recorded Aria Gen 2 gaze estimate. The owner can remove that region separately during review. [Gaze-guided appearance](gaze-memory.md)

## Resume review without duplicating an experience

Review a finished local recording. The importer streams its bytes through a fingerprint before decoding the selected segment. It reads standard numbered VRS chunks in order. A byte-identical copy, rename, or change to chunk boundaries retains the same identity. The encrypted vault stores the fingerprint and source coverage privately. The observation itself holds the approved descriptor. The importer checks for changes to the source during review and refuses a save when the source has changed. [VRS file handler](https://facebookresearch.github.io/vrs/docs/FileHandler/)

The approved range runs from the first selected RGB capture time through the last selected RGB frame or the end of any complete microphone window used by the group, whichever is later. Reapproving a range already covered by one observation returns the saved ID and preserves its description, features, and permissions. A different wall-clock anchor, capture spacing, or review edit leaves the source identity intact. To change a saved observation, open its ID in the desktop Library or use `aitwin edit`.

An episode with one RGB frame and no complete microphone clip has zero duration. Interval withdrawal uses that frame's recorded time. For older imports with cleared timing features, the withdrawal preview recovers the capture end from an authenticated Aria source range when one is available. The preview reads the saved record and source range at the same vault revision. Recovery leaves the stored descriptor untouched. Observations without a verifiable range follow the existing timing review. [Interval withdrawal](privacy.md#withdraw-an-interval-after-review)

The importer presents separately reviewable pieces when a proposed group overlaps an earlier approval. If a single RGB and microphone sample still crosses that boundary, the importer skips its save and continues review. Use a shorter microphone window, disable audio, or start at a later offset to review the disjoint material. The import receipt counts `added`, `already_present`, and `overlap_skipped`. The existing `saved_ids` field includes accepted existing IDs.

Replay provenance requires a segmented format 2 vault. Use `aitwin --vault old.vault migrate owner.vault` to copy a format 1 vault first. Aria observations saved before this feature lack the original recording fingerprint and require manual comparison with earlier imports. Re-encoding a recording or changing its bytes gives it a different fingerprint. Ordinary forgetting releases the source range for later review. Use interval withdrawal with `--forget --block-replay` to protect the approved range from future direct imports and callback replay. [Replay protection](privacy.md#withdraw-an-interval-after-review)

## Reproduce the recording test

Download the upstream synthetic RGB fixture into a temporary directory outside the repository. The integration test verifies its SHA-256 digest before decoding it. Set `AITWIN_ARIA_TEST_VRS` to the absolute path of the downloaded file and run `python -m pytest tests/test_aria.py` in the environment containing the SDK. The test uses an artificial wall-clock anchor. [Pinned synthetic fixture](https://raw.githubusercontent.com/facebookresearch/projectaria_tools/e13fb966a443a7465b6fc0f68f7169bc0187a0b8/data/gen1/aria_digital_twin_test_data/synthetic_video.vrs)

On Windows x64, CPython 3.12.13 and Project Aria Tools 1.7.1 decoded the 1,427,212-byte synthetic fixture. A 40 ms interval produced offsets of 0 and 66,667,000 ns. An end-to-end CLI run accepted the first draft and skipped the second. Reopening the encrypted vault returned one record with the first palette and its recall permission. The same sampling interval with a four-frame limit on the upstream Gen 1 calibration recording produced offsets of 0, 49,998,463, 100,000,625, and 150,441,588 ns. Mock-provider tests exercised edits, clearing features, skipping, and selective persistence. Live glasses and clock alignment during field collection require separate validation. [Pinned Gen 1 calibration fixture](https://github.com/facebookresearch/projectaria_tools/blob/e13fb966a443a7465b6fc0f68f7169bc0187a0b8/data/gen1/aria_unit_test_sequence_calib.vrs)

Set `AITWIN_ARIA_CALIBRATION_VRS` to the pinned Gen 1 calibration recording to reproduce the RGB and microphone integration test. At a minimum frame spacing of 40 ms, seven frames yielded two uncovered 30 ms microphone windows followed by five complete channel-0 windows. The five values ranged from -53.8 to -46.8 dBFS. The first complete window began 14,346 ns after the RGB frame. The fixture test imports the first complete group with recall permission, reopens the vault, and verifies both the audio offsets and the visual feature provenance.

Run the replay verifier with both fixture variables set. With the pinned Windows SDK, the renamed synthetic recording reused the first accepted RGB observation and added only the newly approved frame after splitting. A split of the same bytes into numbered VRS parts also reused the original ID. Recalling the corrected record succeeded after creation withdrawal. Creation continued with newly approved evidence. A calibration group retained the same ID and revision when replayed at sparser intervals. A crossing microphone clip was skipped, a contained clip returned the existing ID, and an interval over the final microphone audio withdrew the calibration group's recall grant. [Verification receipt](../research/aria-replay-results.json)

```sh
uv run --no-sync python scripts/verify_aria_replay.py
```

The Gen 2 verifier reads the pinned RGB and eight-channel Opus fixture with Project Aria Tools 2.4.1. It checks the full 2,400-sample channel window at 16 kHz. Its first and last sample timestamps are 16,332 ns and 149,953,872 ns after the selected RGB frame. The verifier also checks owner approval, a renamed replay and inclusion of the microphone tail in the source coverage. [Pinned Gen 2 fixture](https://github.com/facebookresearch/projectaria_tools/blob/e13fb966a443a7465b6fc0f68f7169bc0187a0b8/data/gen2/aria_gen2_unit_test_sequence_with_bluetooth.vrs)

```sh
uv run --no-sync python scripts/verify_aria_gen2.py --fixture /path/to/aria_gen2_unit_test_sequence_with_bluetooth.vrs
```

## Rehearse assistance and withdrawal from native callbacks

The callback verifier follows one approved observation through the encrypted vault. Recall works with its first grant, and image creation requires the owner to add a separate grant. The owner compares the recording with a synthetic image under the same description. At a fixed seed, the matched pair shows how that choice changes the capture weight and the generated PNG. The renderer uses stored color and spatial statistics.

The owner then previews and confirms creation withdrawal over an interval that starts after the RGB frame and overlaps the microphone tail. The verifier checks that recall continues, the dependent comparison is removed, and the unrelated image can still support creation. A replay of the renamed recording leaves the withdrawn grant in place. The optional output contains metadata and check results. Temporary vaults, comparison images, and the paired export are removed when the verifier exits.

Use the Linux x86-64 setup from the field guide. Supply the same pinned Gen 2 fixture as above. [Aria callback setup](field.md#use-aria-gen-2-callbacks)

```sh
uv run --no-sync python scripts/verify_aria_callbacks.py --fixture /path/to/aria_gen2_unit_test_sequence_with_bluetooth.vrs --output callback-receipt.json
```
