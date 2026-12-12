# Seven-day recall study instrument

The instrument allocates an initial session, prepares independent scoring packets and computes the personal-versus-lexical contrast for the delayed recall outcome. It includes three invented exhibit sets for rehearsal. Each set contains a display card and an accompanying field note. Their structure matches across sets. Their difficulty requires an independent pilot. The wider protocol covers creativity, agency, power planning and the preregistered detail-level mixed model. [Participant protocol](evaluation.md) · [Study script](../scripts/study.py)

## Allocate the study

```sh
uv run --locked python scripts/study.py setup .research-output/recall-private --participants 12 --seed 54672
```

Use a new directory accessible only to the study team. These working CSV files contain plaintext. Apply the local account's folder permissions and use encrypted storage for participant work. The random 96-bit participant and trial codes contain no names. Maintain any consent or recontact register separately. Allocate participants to enrollment slots in order. A recorded seed reproduces condition and exhibit assignments for the same slot sequence. Independent random codes change on a new run.

Each participant receives unaided, lexical and personal assistance conditions in three successive periods, with a fresh exhibit set in each. Each complete six-person block uses every condition order and every exhibit order once. Each of the nine condition/set pairings occurs twice. Across 36 slots, all 36 combinations of condition sequence and set sequence occur once. An incomplete block can lose balance. Preserve the seed and record attrition for each order.

| Facilitator file | Use |
| --- | --- |
| `schedule.csv` | Follow the period, condition and set assigned to each participant. Enter the immediate response, confidence from 0 to 100 percent, and elapsed seconds. |
| `exhibits.csv` | Present the indicated display card. Read the corresponding field note using a standardized delivery. Ask only the immediate cue during the initial session. Keep the immediate answer key private. |
| `sessions.csv` | Enter the local calendar dates of both sessions using `YYYY-MM-DD`. Leave a missed session blank. |
| `responses.csv` | At follow-up, present only the current participant's nine cues in file order. Enter each verbatim response. Record an explicit failure to recall, such as “I do not remember,” as a response. A blank cell indicates missing collection. |
| `key.csv` and `design.json` | Keep the allocation, trial key, seed and reference digest with the facilitator. The analysis checks the private key digest. |

Use the same apparatus and time budget in all three initial periods. In the unaided period, remove access to personal records. For the two assisted periods, use the same permitted corpus, cue, retrieval budget and encoder. Construct `PersonalModel(records, preference_weight=0.0)` for the lexical condition and `PersonalModel(records, preference_weight=0.25)` for the personal condition. Use explicit owner ratings on previously collected experiences. Keep the optional semantic encoder disabled in both arms for this comparison. Log displayed evidence identifiers and verify during piloting that both arms can retrieve multiple relevant observations. A participant can decline to retain any episode. [Model API](model.md)

## Run allocated participant sessions

Use the enrollment slot assigned during setup. The following commands run slot 1. Repeat `earlier` for each separate earlier experience that the participant wishes to rate. The participant enters their own description, reaction and decision about recall access. Every slot has a dedicated encrypted study vault inside the private study folder. The owner supplies its passphrase. Access to the delayed session requires no vault passphrase.

```sh
uv run --locked python scripts/study_session.py earlier .research-output/recall-private --slot 1
uv run --locked python scripts/study_session.py initial .research-output/recall-private --slot 1 --limit 2
```

The initial runner presents each of the three allocated exhibits in period order. Show the display card and read its field note using the same procedure for every participant. The participant can approve or decline each of the six observations separately. After these encounters, the runner presents each assigned immediate cue. The unaided period presents the cue alone. The two assisted periods use the same cue construction, current recall-permitted corpus, fixed retrieval budget and lexical encoder. Their preference weights are 0 and 0.25. Only explicit ratings from earlier experiences contribute to the preference component. With no rated earlier items the two rankers can produce identical evidence. The private presentation log records the actual evidence IDs, corpus revision, eligible source count and number of signed ratings for each assisted period. Immediately before showing evidence, the runner verifies and reserves the vault revision used for retrieval. It writes the presentation audit and displays the evidence during that reservation. It releases the reservation before the answer prompt. A concurrent withdrawal before display leaves the trial ready to rerun with current permissions.

Use `--one-period` to finish a single outstanding period. Repeat the command with the same budget to continue. Each trial records the submitted response, elapsed seconds from cue presentation to submission, and a confidence judgement from 0 to 100. Enter `/skip` for missing collection and `/stop` to pause. A substantive “I do not remember” is an observed response. After a pause during confidence entry, the runner asks only for confidence. A pause before submitting an answer can require a repeated cue presentation. The audit log retains each presentation attempt. Complete all three periods, including any explicit skips, before starting follow-up. Use a private terminal with scrollback and logging disabled, conceal the sources between phases, and maintain the same external time limits across conditions. Pilot the exposure timing and retrieval differences before enrollment.

```sh
uv run --locked python scripts/study_session.py followup .research-output/recall-private --slot 1
uv run --locked python scripts/study_session.py export .research-output/recall-private .research-output/recall-collected
```

Run follow-up on the scheduled day. The participant sees the nine unaided cues in the originally randomized order. The program conceals assignment, criteria and source records throughout follow-up. It saves each response before continuing. Reopening the command resumes at the next unanswered cue. The visit date comes from the local computer. The original analysis classifies completed follow-ups outside the seven-day window separately. The runner records each active calendar date in a private visit log. A visit that spans midnight can resume. The export leaves its single-date field blank and preserves the full set of dates in `visit_days.csv`. The original analysis consequently excludes this timing deviation from its paired estimate. An active slot admits one collection process at a time.

Export creates a new private folder containing the original design and scoring key, the updated schedule, visit dates, delayed answers and a private presentation log. The original allocation CSVs stay available for audit. The collection journal, returned packets, responses and evidence identifiers require protected storage. Review the exported verbatim responses for accidental disclosures before producing blinded packets. Keep any redaction record with the authorized study team. The public repository contains the instrument, invented stimuli and automated rehearsal. Aggregate results intended for release require the study's disclosure review.

## Collect and score delayed recall

At seven days, remove tool and source access for everyone. The three questions for each set ask about the badge shape, cord color and number of notches. The initial session tests tool identity. Confirm the wording and record any departure from the protocol. Remove names and accidental disclosures from any scorer copy before preparing packets. Keep a consistent approved response text for subsequent analysis.

```sh
uv run --locked python scripts/study.py blind .research-output/recall-collected .research-output/scorers --seed 123
```

Distribute each rater's sheet separately. It contains the cue, criterion, response and an opaque trial code. The two sheets use different row orders. Each rater independently scores the reserved detail in `correct`. Enter `1` for an accurate equivalent of the criterion, including spelled-out numbers, and `0` for an incorrect, contradictory or explicitly unrecalled detail. Enter additional unsupported claims in `unsupported_notes`. A blank score remains unresolved. Agree on the codebook and acceptable synonyms before scoring. Scorers should not see condition labels, the participant schedule or one another's ratings.

Each independent scorer can enter judgements in their assigned CSV using `study_session.py score PATH`. The command saves each submitted judgement and preserves earlier grades on resume. After both independent sheets return, the facilitator can generate a separate third-scorer packet containing only discrepancies. Keep each scorer's working directory separate. The third scorer sees the cue, criterion and response. Enter the third scorer's decisions against their original trial codes. The script uses adjudication only when the first two binary scores disagree. Each scoring sheet is checked against the source response and criterion during analysis. After an intentional response correction, generate fresh packets in a new directory and rescore the affected response. Unsupported notes require separate coding for secondary analysis.

```sh
# Each scorer runs score on their own copy of the assigned packet.
uv run --locked python scripts/study_session.py score .research-output/scorers/rater1.csv
uv run --locked python scripts/study_session.py score .research-output/scorers/rater2.csv
# The facilitator prepares a fresh third-scorer file after receiving both packets.
uv run --locked python scripts/study.py disagreements .research-output/recall-collected .research-output/scorers .research-output/disagreements.csv
uv run --locked python scripts/study_session.py score .research-output/disagreements.csv
```

## Compute the primary descriptive contrast

```sh
uv run --locked python scripts/study.py analyze .research-output/recall-collected .research-output/scorers --adjudicator .research-output/disagreements.csv --seed 2026 --samples 10000
```

The JSON report gives scheduled participants, initial and follow-up date counts, seven-day completions and per-condition detail denominators. The primary analysis includes participants tested exactly seven calendar days later who have all three resolved details in both assisted conditions. Each person's condition score is the fraction of the three reserved details recalled accurately. The effect in percentage points is 100 times the mean within-person difference in score, personal minus lexical. A missing unaided score leaves an otherwise complete assisted pair eligible.

When the collection folder contains the private `evidence.jsonl` export, `analyze` also reports an `assisted_revision_check`. It counts complete day-seven pairs with one shared vault revision across all logged displays in both assisted conditions. A pair with both arms logged and more than one observed revision is varied. An earlier display on a different revision counts even if the final displays used the same revision. A pair with either arm absent from the log has missing evidence. The report gives a descriptive effect for matched pairs only. The primary result still includes all eligible complete pairs. The additional result exports counts and the effect without copying the private presentation records or their identifiers. Keep the log private and describe any changes in permissions and eligibility in the study report. Participants can still withdraw a recording during the study.

The interval uses the 2.5th and 97.5th percentiles of the bootstrap means. Each replicate samples complete participants with replacement and retains their paired scores. The report includes both condition means over these same participants, excluded counts by reason and the raw independent rater agreement numerator and denominator. Zero complete pairs yield an undefined effect. The interval requires at least two pairs. Few participants, repeated identical differences or selective attrition can produce a misleadingly narrow interval. A separate executable Bayesian mixed model uses all resolved day-seven items and reports probabilities adjusted for period and exhibit set. Preregister the inferential method and missing-data sensitivity analyses for the confirmatory study. [Detail-level model, assumptions and synthetic fit](study-mixed.md) [Bootstrap method](https://doi.org/10.1214/ss/1177013815) · [Analysis protocol](evaluation.md)

## Rehearse with synthetic ratings

```sh
uv run --locked pytest -q tests/test_study.py tests/test_study_session.py
```

The worked test schedules six invented participants. Two have complete, on-time pairs with personal-minus-lexical differences of 100 and 0 percentage points. One personal item lacks a response. One lexical item lacks adjudication. One follow-up falls on day eight. One follow-up has no recorded date. The expected complete-pair mean is 50 percentage points, with a deliberately imprecise bootstrap interval spanning 0 to 100. The test also checks the allocation across 36 slots, key separation, missing observations and stale grades. These values are software test expectations. [Synthetic test](../tests/test_study.py)

A second rehearsal runs a synthetic participant through all three assigned conditions, pauses and resumes delayed collection, exports all nine responses, obtains two independent artificial grades per trial and resolves one deliberate disagreement. The aggregate report returns one complete pair. A separate regression interrupts confidence collection, verifies that delayed collection waits, resumes the confidence judgement without repeating the source display, and distinguishes an explicit skip from a pause. The fixture clock advances seven days. All examples use invented data. [Participant runner](../scripts/study_session.py) · [Synthetic end-to-end rehearsal](../tests/test_study_session.py)
