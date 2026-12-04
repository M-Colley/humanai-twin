# Review episodes from sampled experience

An episode groups consecutive samples that carry similar sensory evidence. The owner can inspect the samples, split a proposed episode, correct its description, record a reaction and choose which model uses may access it. This lets a researcher test how much review effort compression saves and which details a participant wants to recover.

## Capture and review

Initialize an encrypted vault. Start a bounded field session with a camera and microphone. Six 2-second clips and six images are scheduled over one minute in this example.

```sh
aitwin --vault owner.vault init
aitwin --vault owner.vault session --mode paired --duration-seconds 60 --interval-seconds 10 --clip-seconds 2 --episodes --visual-memory
```

A local vision model can supply labels or captions. A local Vosk model can supply spoken words. Add `--vision-model PATH` and `--speech-model PATH` to the command. Add `--episode-text-model PATH` for MiniLM comparisons of the resulting descriptions. Without these weights the system uses color, PCM level and any available words. The optional visual descriptor adds orientation and texture information. The field command requests an explicit start and closes acquisition before review. Public Aria recordings provide an alternative source with device-clock timestamps. [Field sessions](field.md) · [Aria RGB and microphone capture](aria.md) · [Model preparation](../scripts/prepare_models.py)

| Review input | Action |
| --- | --- |
| `x` | Inspect the original encoded samples and enter the first slot of the new piece. Each piece opens with its original description and source annotations. Selected permissions and feature removal carry forward for separate review. |
| `e`, `r`, `t` | Replace the description, choose a reaction, or change the tags. Replacing the description clears the attribution of individual lines to sensors. |
| `u` | Permit `recall`, `create`, both, or neither. Blank input here clears both. The initial permissions are empty unless the owner supplied command-line defaults. |
| `c` | Remove every structured feature, including timing provenance and the compact visual descriptor. |
| `s` | Commit this draft to the encrypted vault. |
| Enter or `n` | Discard this draft. |
| `q` | Stop review. Earlier explicit saves persist. |

The review terminal displays sensitive descriptions and feature values. The review process holds source descriptors in RAM. Participants can discard a piece that contains someone else's speech. In a field session, `--bystander-control` opens a separate window with a stop action that discards the remaining unsaved pieces. Position the public control within reach and keep the owner's review terminal private. Establish bystander consent and verify that people can see the recording state on the actual apparatus. [Field procedure](field.md)

## Boundaries and evidence

The detector compares each sample with the previous sample and the first sample in the current group. A change in either comparison starts a new group when any available channel crosses its threshold. The anchor allows gradual drift to accumulate. A single changed sample can form its own group. Thresholds are engineering defaults for the supplied fixture. Evaluate them against independently collected participant boundaries for each sensing arrangement.

| Channel | Comparison | Boundary threshold |
| --- | --- | --- |
| Image palette | Larger of the two mean nearest-color distances between palettes in normalized RGB space | 0.20 of the RGB cube diagonal |
| Audio | Absolute difference in RMS level | 12 dB. Digital silence uses a comparison value of -96 dBFS. |
| Words | One minus Jaccard similarity of unique case-folded words after stop-word removal | 0.70 |
| Optional local MiniLM | One minus cosine similarity of text embeddings | 0.60 |
| Optional visual descriptor | One minus cosine similarity of appearance vectors | 0.12 |

Each missed scheduled slot or excessive elapsed time breaks the group. The new episode records the gap and the number of explicitly skipped slot indices. Consecutive indices can still have a long temporal gap. A gap reports missing coverage. It provides no evidence of an intervening activity. Changes in modality, encoder, available features, owner reaction, tags or proposed permissions also start a new group. Each standalone text note gets its own episode. A change in an owner note attached to sensory samples also starts a new episode. Encoders produce fallible descriptions. The owner supplies reactions.

Each draft retains the sensory features of the middle sample, using the earlier middle sample for an even count. It records the representative slot, timestamp and encoder. Aria records also identify the first, last and representative RGB offsets in nanoseconds. Each distinct transcript, caption or other meaningful line retains the first slot where it appeared. Repeated lines, raw media and intermediate embeddings are discarded during aggregation. Each episode reports its sample count and the maximum distance from its representative in each available channel. These distances measure descriptor variation. They cannot quantify loss of identity, meaning or experience in the original signal. Events occurring wholly between captures remain unobserved.

## Python interface

```python
from aitwin.episodes import EpisodeSegmenter, review, segment, segment_field

proposals = segment(drafts, max_gap_seconds=30, cuts=[3])
outcome = review(drafts, vault, max_gap_seconds=30, cuts=[3])
```

Both calls expect individual unsaved observations in chronological order. Slot numbers are zero-based. The cut identifies the first sample of a new episode. Pass a replayable sequence to the two calls above. For a one-shot generator, call `review` directly. Use `segment_field(drafts, report)` to carry forward missed and failed capture slots. Use `review(drafts, vault, slots=indices)` for data with explicit slot numbers. The return value maps each explicitly approved slot to its saved record ID. A custom `save(edited, original)` callback can persist a reviewed draft and return its ID. Its second argument retains the proposed features and source range, even after the owner clears or edits the draft.

`EpisodeSegmenter.push(draft, slot=i)` emits a completed event when the next event begins. `finish()` emits the last event and resets the segmenter. Capacity defaults to 60 source samples and permits 1 to 120. A capacity boundary also limits the combined human-readable description to 32,000 characters. Streaming review needs one group of source descriptors and one lookahead sample. The aggregate report grows with the number of approved source slots and saved episodes. The field acquisition stage holds up to 120 encoded samples before the devices close. The grouping algorithm has a bounded working set independently of recording duration.

## Replaying an approved recording

The journey importer uses a stable stream name for one immutable chronological manifest. Its slot numbers count valid data rows from zero and exclude blank lines. Replay the complete manifest with the same ordering and stream name. Use a separate stream name for a different recording. Attaching another name to the same physical media creates a different import identity.

Approving any subset of a previously saved episode preserves its original ID, corrected description and current permissions. If one proposal crosses a previous approval, the terminal identifies the overlapping slots and presents the pieces separately. Each unclaimed piece requires its own save. Replaying after a withdrawal of model permissions keeps those permissions withdrawn. Forgetting an episode releases its slot range. A subsequent explicit save of those source slots creates a new ID. Clearing all features during review still preserves this private replay identity in the encrypted vault catalog. [Replay storage semantics](storage.md)

## Reproduce the boundary test

```sh
python scripts/verify_episodes.py --check
python scripts/prepare_models.py --dest models fixtures semantic
python scripts/verify_episodes.py --image models/fixtures/dog.jpg --audio models/fixtures/test.wav --visual-memory --semantic-model models/semantic --check
```

Eight seeded runs encode actual PNG and PCM16 WAV inputs. Each run schedules 16 slots, drops one slot, briefly changes the image tint and introduces two audio-level changes. The test applies independent brightness and amplitude jitter. The second command downloads checksum-pinned fixtures and weights. The final run uses the public PyTorch dog photograph and Vosk speech recording with the same imposed changes. The text counterexample supplies explicit transcripts to the segmenter. [Fixture manifest](../scripts/prepare_models.py) · [Replay and scoring](../scripts/verify_episodes.py)

| Measure | Observed on the reference media |
| --- | --- |
| Encoded samples and review drafts | 120 samples produced 48 drafts. |
| Exact observed-change boundaries | 32 true positives, 0 false positives and 0 misses. Each one-sample excursion and its return were represented. |
| Gap detection | 8 of 8 gaps, 0 spurious gaps. |
| Cut at every observed sample baseline | 32 true positives and 72 false positives. |
| Shared palette, rotated stripe layout | The palette comparison missed the rotation. The visual descriptor detected it. |
| Paraphrase followed by a topic change | Word overlap split both. MiniLM split only at the topic change. |

These deterministic comparisons establish behavior under applied perturbations. HCI evaluation requires human annotations of event boundaries, sufficient sampling density, review-time measurements, missed private information, and reports of owner edits and disagreements. Appearance changes, lighting and camera motion can all induce cuts. Two visually similar activities with similar audio can merge. In experiments with videos of everyday activity, Zacks and colleagues found that viewers had difficulty predicting subsequent actions at subjective event boundaries. The present detector uses sampled changes as candidate boundaries for participants to correct. [Zacks et al., Prediction Error Associated with the Perceptual Segmentation of Naturalistic Events](https://repository.library.washu.edu/psych_facpubs/1/)
