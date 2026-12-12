# Evaluating personal recall, creation and control

## Reproduce the software benchmark

Run both commands from the repository root. The second command takes a locally provisioned MiniLM checkpoint. Add `--details` to inspect each paired lexical and personal prediction. The script writes JSON to standard output and exits nonzero for a failed regression. It creates and removes temporary encrypted vaults and rendered PNGs.

```sh
uv run --locked python scripts/evaluate.py --details
uv run --locked --extra semantic python scripts/evaluate.py --semantic-model /path/to/minilm
```

The MIT-licensed fixture contains four artificial owner profiles. Each profile has six rated history records and six later unrated observations. All four owners encounter the same later material. They assign different reactions to the earlier records. Three cues ask the model to choose between trees, instruments or pigments. For each cue the two relevant candidates have equal lexical similarity. Their IDs give the lexical condition a reproducible tie order. Each owner's target was specified in the fixture. These targets encode a stable preference transfer assumption. Real preferences can depend on context or change with time. [Fixture](../research/experiences.json) · [Scoring script](../scripts/evaluate.py)

### Recorded results

The machine-readable run includes the input hash, dependency versions, checkpoint hashes and all paired ranking predictions. [Benchmark results](../research/benchmark-results.json)

| Check | Result |
| --- | --- |
| Top-ranked target, lexical model with feedback weight zero | 6/12 |
| Top-ranked target, lexical model with owner reactions | 12/12 |
| Top-ranked target, hybrid MiniLM model with owner reactions | 10/12 |
| Exact citation and quoted text, lexical personal brief | 12/12 |
| Rejection of unseen topics, lexical and hybrid models | 8/8 each |
| Relevant result in first five for “wooded watercourse”, lexical and hybrid | 0/4 and 4/4 |
| Abstention for the unrelated cue “stream a video”, lexical and hybrid | 0/4 and 4/4 |
| Absence before arrival and retrieval after arrival, lexical model | 4/4 each |
| Other owners' unique cues produce empty results, lexical model | 12/12 |
| Recall allowed after creation permission is withdrawn, lexical model | 4/4 |
| Empty retrieval after deletion and reopening, lexical model | 4/4 |
| Hybrid creation after revocation equals a fit without the record | 4/4 |
| Hybrid outputs after deletion and reopening equal the prior state | 4/4 |
| Pairwise PNG equality agrees with the selected tree species | 6/6 |

The semantic run used Python 3.12.13, scikit-learn 1.9.1, NumPy 2.5.5, Pillow 13.0.0, cryptography 51.0.1, ONNX Runtime 1.32.0 and tokenizers 0.23.3. The similarity cutoff was 0.40. Both methods saw identical challenge cues under all four profiles. The counts therefore represent two independent challenge utterances. The baseline and personal models use identical data and lexical processing. The Python argument `preference_weight=0.0` removes the personal ranking term while preserving permissions and exclusions. The runner emits the fixture SHA-256 and the two checkpoint hashes. [Model revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

The fixture tests whether changing one owner's inputs changes retrieval and rendering in the expected direction. The ranking ties make the personal feedback term identifiable. They also favor a learner that transfers ratings between repeated object names. Each test of revocation or deletion uses the public vault API. The reopened vault supplies a fresh model. Pixel equality tests rendering determinism and the effect of supported tags. A study with participants is needed to measure memory, creativity and agency.

## Rehearse a dual-clock comparison

```sh
uv run --locked python scripts/verify_knowledge_cutoff.py --check
```

Event time describes when an experience occurred. Knowledge time records when its current version entered the vault. A recording can occur one day and gain approval on a later day. A later description, reaction, or permission correction also changes the evidence available to the model. Set `--before` and `--known-before` together when both clocks must precede a cutoff. The fixture sets both boundaries at the same UTC instant. Knowledge-time filtering excludes versions with unknown approval times.

The script uses synthetic media, fixed clocks, encrypted vaults, and the ordinary CLI. It imports an earlier recording after the cutoff, corrects a description and reaction, grants recall to a previously withheld observation, and stores backdated feedback and a reset. The two-cutoff fit compares against a control containing the retained eligible observations. The script checks the ranked evidence and seeded PNG, then repeats the fit after rekeying. A later withdrawal removes permission and dependent feedback from subsequent fits. The JSON report lists each check and the three PNG hashes. Use `--output PATH` to save the report. [Assay script](../scripts/verify_knowledge_cutoff.py)

A retrospective fit uses the eligible record versions still present in the vault. Collect both conditions at each registered visit if the study needs the exact earlier prediction. Run each comparison from one authenticated vault revision, and retain only the outcome measures the participant approves for study use. Record any later change in consent as a protocol event. This assay measures software behavior with invented observations.

## Rehearse search by image and sound

```sh
uv run --locked python scripts/verify_sensory_cues.py --check
```

Two synthetic recordings have identical captions and image palettes. They differ in stripe direction and sound frequency. Later search cues shift the image phase by one pixel and change the tones, phase, amplitude, and sampling rate within the same sound bands. The assay tests image and audio recall independently and together. It also checks a deliberately mismatched audiovisual cue, a backdated import, and an unapproved matching record. A sound cue alone selects a visual source for generation. The resulting image follows its stripe direction. Later withdrawal removes that source from the corresponding use. The report checks reproduction and unchanged vault contents after using a cue. [Assay code](../scripts/verify_sensory_cues.py) · [Scoring and controls](sensory-cues.md)

## Participant protocol

### Apparatus

The `contrast` command produces a blinded pair from one owner and one cue for a within-cue intention-fit judgment. The matched authoring instrument runs two blocks in which the participant edits a prompt, produces and selects an image, and approves what to share with judges. [Fixed-image comparison](journey.md#compare-what-feedback-changed-for-one-owner) · [Matched authoring instrument](study-authoring.md)

Use the same capture computer, display, interface, query budget, renderer, image dimensions and seed schedule for all assisted conditions. Record the library versions, model revision, prompt, task order and permission state. Create one local vault per participant. Stage the experiences with printed exhibits, previously licensed audio and study-owned objects. Ask participants to approve each observation and to exclude people or identifiers before saving.

### Procedure

1. Each participant encounters three matched sets of exhibits. Before the session, the facilitator records the factual details present in each exhibit. Participants record which observations they want to keep. They then rate their own reactions to a separate set of earlier experiences.
2. Assign the three exhibit sets to unaided recall, lexical retrieval with feedback weight zero, and retrieval with owner feedback. Counterbalance condition order and exhibit assignment across participants. Keep descriptions, source access and ranking budgets identical across assisted conditions. Use fresh items across blocks. Obtain a cued recall response and a confidence rating after each trial.
3. At a fixed delay of seven days, administer a new unaided test on reserved factual details for each earlier condition. This outcome measures later recall after participants lose access to the tool. Record completion of the delayed session and its timing.
4. For the creative task, give each participant two matched design briefs. Use the same local generator and retrieval configuration in both blocks. One condition disables owner reaction scoring and learned activity comparisons. The other uses both. Offer the same editing controls, time and attempt budgets. Counterbalance the briefs and conditions. Collect the final creation and the participant's stated intention.
5. In a separate control task, ask participants to inspect the evidence behind a brief, correct a description, revoke creation permission while preserving recall, and delete an observed episode. Ask them to predict which outputs will change before applying each action. Repeat the cue after the operation and assess the prediction against the observed state. Use the synthetic runner to rehearse the task sequence and the measure export. [Agency study runner](study-agency.md)

### Measurements

The primary outcome is the proportion of reserved details recalled accurately and unaided after seven days. Two scorers who are blind to condition independently classify each detail using the exhibit key. Count unsupported details separately. Resolve disagreements with a third scorer and report agreement. Immediate recall, response time, confidence calibration and false details provide secondary measures.

For creative work, collect the published Creativity Support Index after each tool condition. Follow its published factor weights and scoring procedure. Separately ask domain judges to rate the final work for creativity on a 1 to 7 scale with anchors of very low and very high. Randomize presentation and conceal system condition. Collect a participant rating of fit to their stated intention with the same anchors. [Creativity Support Index](https://doi.org/10.1145/2617588) · [Consensual assessment technique](https://doi.org/10.1037/0022-3514.43.5.997)

For agency, record correct prediction of each permission transition, task completion, time and unintended disclosure. After each operation, ask how much control the participant felt using a 1 to 7 scale anchored at no control and complete control. This task-specific item requires validation. Ask participants which evidence they would feel comfortable keeping and which outputs surprised them.

### Participants

Recruit adults from the intended participant population. Record prior experience with generative tools, language of use and access needs. Participants can choose a supplied synthetic experience set for practice and withdraw their own material. Conduct an independent pilot to estimate item difficulty, intraclass correlation and delayed-session attrition. Use these estimates in a simulation before fixing sample size. Target 90% power at two-sided alpha .05 for a 10 percentage point difference in delayed accuracy. Document and justify the smallest meaningful effect with intended users before recruitment. [Mixed-model power simulation](https://cran.r-project.org/web/packages/simr/index.html)

### Analysis and release

Preregister the primary delayed personal-versus-lexical comparison, randomization, exclusions and missing-data sensitivity analyses before the main study. Fit a binomial mixed model to detail-level accuracy with condition, order and item set as fixed effects. Include participant and item random intercepts and a condition slope within participant where identifiable. Report adjusted probabilities, absolute differences and 95% confidence intervals. Analyze ordinal judgments with cumulative-link mixed models including participant, stimulus and judge as applicable. Report secondary contrasts with Holm adjustment. Assess delayed-session attrition by condition order and baseline performance.

Release the preregistration, synthetic fixtures, task stimuli, scoring codebook, software version, analysis code and disclosure-reviewed aggregate outcomes under permissive terms. Record publication identifiers upon release. Individual recordings, descriptions and images remain under participant control. The present repository contains synthetic observations and software results. Participant recruitment and empirical validation remain open.
