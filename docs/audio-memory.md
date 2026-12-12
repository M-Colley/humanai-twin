# Learn from the sound of an experience

An owner can keep a coarse summary of a sound while reviewing an observation. In **Capture and review**, choose **Local models → Encode broad sound bands** before opening a WAV or recording a clip. For recordings imported from files, use `--audio-memory` with `capture`, `journey --manifest`, `session` in audio or paired mode, or `aria --audio-seconds`. The option starts off. The preview shows the band proportions. Review the description and grant recall, creation, both, or neither before saving. [Live capture](field.md) · [Aria import](aria.md)

```sh
uv run aitwin capture --image bank.png --with-audio bank.wav --visual-memory --audio-memory --use recall --use create
uv run aitwin journey "forest stream" --context "illustrating my walks" --teach
```

Choose **Remove sound summary** in the desktop editor, press `b` during interactive recording review, or run `aitwin edit ID --clear-audio-memory` for a saved record. The dedicated removal preserves other encoded features and current grants. Saving a correction invalidates comparisons that depended on that record. Reimporting a source recognized by replay preserves the previously approved representation and permissions. [Corrections and withdrawal](privacy.md)

## Representation and use

The audio encoder estimates power spectral density locally with 50 ms Hann windows and 50% overlap. It sums the spectrum in six bands with edges at 80, 160, 320, 640, 1,000, 2,000 and 3,800 Hz. It normalizes their relative energy and allocates 20 integer units across the bands. One unit represents five percentage points. A clip must last at least 100 ms. The reported bands need at least 10% of the clip's spectral energy and an in-band power of at least −80 dBFS. The same frequency edges apply across the supported 8 to 48 kHz input rates. [SciPy Welch implementation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)

The encrypted record can hold the six integers and their version. The transform discards the waveform, time order and phase. The proportions may still reveal information about speech or surroundings. Speech transcription uses a separate local model selection. Sources in a recording group may differ in acoustic distribution, so the episode detector considers changes in the opted-in summary during review.

A text, image, or sound cue selects relevant experiences. A choice model then uses the square roots of the band proportions alongside text and visual features. Its input scales the unit sound vector by `1/√2` and retains the earlier joint normalization of text and visual features. This lets a choice based on a sound influence the selection and mixture of image evidence for one activity and purpose. The comparison shows sound bands and the ranked result labels the sound summaries that were available. Creation and recall draw on their current grants. When both records have sound summaries, substantial sound differences can also keep nearby recall hits separate. [Sound cues](sensory-cues.md) · [Choice model](model.md#fit-an-activity-from-owner-feedback)

## Reproduce the two-day experiment

The verifier uses four synthetic owners who teach preferences for two sounds paired with the same image and caption. On the next day, the verifier uses unseen frequencies within the same bands. The pair has new phase and amplitude. Identical captions hold text relevance constant. The assignment of sound to horizontal or vertical image patterns is reversed in half of the trials. The verifier holds the render seed fixed, removes held-out sound summaries, disables feedback and withdraws creation permission in separate comparisons.

All four synthetic owners favored the intended held-out sound with evidence weight 0.739. The same pairs divided their weight equally with feedback disabled or the held-out sound summaries removed. The learned procedural images followed the assigned orientations. Withdrawing creation permission from a training record removed its dependent comparisons and restored the identical feedback-free PNG. Independently permitted recall still included the training observation. These findings measure synthetic transfer under matched inputs. Participant preference, everyday sound recognition and the privacy of speaker information require separate evidence. [Results and runtime versions](../research/acoustic-choice-results.json)

```sh
uv run --locked python scripts/verify_acoustic_choice.py --check
```
