# Gaze-guided appearance from Project Aria

Eye gaze can select a region of an Aria Gen 2 camera frame for the twin to summarize. The wearer can keep the region among a reviewed experience's features, remove it selectively, or discard the experience. The region contributes color and texture statistics to approved recall and image creation. Whole-frame appearance remains available when the wearer enables visual memory separately.

## Import a recording

Use Project Aria Tools 2.4.1 and a completed Gen 2 VRS recording with RGB camera calibration and on-device eye gaze estimates. Use the first RGB frame's measured wall time, or supply the recording's fitted clock alignment. The importer reads the VRS locally. [Aria recording import](aria.md) · [Pinned recording reader bindings](https://github.com/facebookresearch/projectaria_tools/blob/e13fb966a443a7465b6fc0f68f7169bc0187a0b8/core/python/VrsDataProviderPyBind.h)

```sh
aitwin --vault owner.vault aria walk.vrs --first-frame-at 2026-01-02T09:00:00+01:00 --interval-seconds 1 --max-frames 6 --visual-memory --gaze-memory
```

Review the **Wearer gaze region appearance** sentence with the draft. Press `g` to remove that feature, `u` to set recall or creation permission, and `s` to save the draft. Both permissions start empty in this example. Split pieces inherit a decision to remove the region. The terminal displays personal descriptions and belongs on the wearer's private screen.

## Sample from the glasses

In desktop Field Session, select **Aria glasses** or **Aria recording**. Enable **Gaze appearance** in the setup options. The command-line flag is `--aria-gaze-memory`. Live capture needs a compatible Gen 2 streaming profile, calibrated RGB, on-device gaze callbacks, and the existing USB and certificate setup. The public stop window identifies gaze use during capture or replay. [Field procedure](field.md) · [Aria Gen 2 SDK callbacks](https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/client-sdk/api)

## Search and create

Use an image cue in Recall or a gaze-informed creation in Activity. With an approved region, the twin uses its appearance for image-cue matching, preference learning, and the visual pattern or local Klein guide. Private Activity evidence labels the source as a **gaze-selected region**. The contrast task exports generated pictures with the usual generic image label. [Private image and sound cues](sensory-cues.md) · [Activity workflow](journey.md)

```sh
aitwin --vault owner.vault journey --context "illustrating my walks" --purpose create --cue-image prompt.png --output result.png
aitwin --vault owner.vault edit EXPERIENCE_ID --clear-gaze-memory
```

The Library's **Remove gaze region** action has the same effect after saving the edit. This keeps any ordinary appearance feature, invalidates activity comparisons that used the old observation, and removes the region from future matching and creation. Withdrawing creation permission removes the entire observation from creation. Forgetting the observation can also block its source interval from later replay. A copy of the original VRS keeps its own sensor records. [Ownership and withdrawal](privacy.md)

For a study, hold the observation set and renderer fixed while varying whole-frame and gaze-region appearance. The viewer collects a blinded choice. [Matched gaze study](gaze-study.md)

## Measurement

The reader uses the first gaze estimate collected within 40 ms on or after the selected RGB frame. A paired callback restricts the estimate to the clip's covered device-time interval. A direct import also keeps the search inside one RGB sampling interval. Timestamps are compared on the Aria device clock with allowance for the SDK's microsecond precision. The estimate needs valid combined gaze and a valid spatial point. The code projects this point from the central pupil frame into the calibrated, unrotated RGB frame and checks that the calibrated and decoded resolutions match. The centered crop spans a quarter of the shorter image dimension and clips at the image border. It becomes a compact distribution of colors and directional frequencies. The draft stores no gaze sample timestamp, point, ray, crop bounds, eye image, or gaze history. Ordinary RGB drafts remain available when valid gaze is absent. [Aria gaze and calibration tutorial](https://facebookresearch.github.io/projectaria_tools/gen2/research-tools/dataset/pilot/tutorials/vrs_loading) · [Pinned eye gaze conversion](https://github.com/facebookresearch/projectaria_tools/blob/e13fb966a443a7465b6fc0f68f7169bc0187a0b8/core/data_provider/players/EyeGazePlayer.cpp)

A successful direct import includes the whole gaze search window in the protected source range. This preserves replay withdrawal without keeping the chosen estimate's exact time. An already approved or protected range uses the same replay identity when gaze memory is enabled. Use a new, unapproved range to collect new gaze appearance evidence. A paired field session uses its existing RGB and microphone span.

The 40 ms window and crop fraction are research settings. Field measurements should characterize calibration error, time matching during head motion, skipped estimates, and whether wearers recognize the resulting appearance summaries. [Evaluation protocol](evaluation.md)

## Repeat the checks

The controlled tests use two synthetic appearances with equal palettes and different stripe directions. They verify that changing the approved gaze region changes image-cue retrieval and a seeded visual guide. Removing the region restores the whole-frame result. The native assay uses Meta's pinned Bluetooth recording. It checks calibration, direct import, SDK callback replay, owner review, and withdrawal of a range that covers gaze after the RGB timestamp. [Controlled tests](../tests/test_gaze_model.py) · [Native verifier](../scripts/verify_aria_gaze.py) · [Pinned VRS](https://github.com/facebookresearch/projectaria_tools/blob/e13fb966a443a7465b6fc0f68f7169bc0187a0b8/data/gen2/aria_gen2_unit_test_sequence_with_bluetooth.vrs)

```sh
uv run --locked pytest -q tests/test_aria_gaze.py tests/test_gaze_model.py
uv pip install projectaria-tools==2.4.1 projectaria-client-sdk==2.6.0
uv run --no-sync python scripts/verify_aria_gaze.py --fixture aria_gen2_unit_test_sequence_with_bluetooth.vrs
```
