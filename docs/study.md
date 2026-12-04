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

## Collect and score delayed recall

At seven days, remove tool and source access for everyone. The three questions for each set ask about the badge shape, cord color and number of notches. The initial session tests tool identity. Confirm the wording and record any departure from the protocol. Remove names and accidental disclosures from any scorer copy before preparing packets. Keep a consistent approved response text for subsequent analysis.

```sh
uv run --locked python scripts/study.py blind .research-output/recall-private .research-output/scorers --seed 123
```

Distribute each rater's sheet separately. It contains the cue, criterion, response and an opaque trial code. The two sheets use different row orders. Each rater independently scores the reserved detail in `correct`. Enter `1` for an accurate equivalent of the criterion, including spelled-out numbers, and `0` for an incorrect, contradictory or explicitly unrecalled detail. Enter additional unsupported claims in `unsupported_notes`. A blank score remains unresolved. Agree on the codebook and acceptable synonyms before scoring. Scorers should not see condition labels, the participant schedule or one another's ratings.

Preserve both independent sheets. Give the third scorer the discrepant trials from `adjudicator.csv` with no condition or prior rating. Enter the third scorer's decisions against their original trial codes. The script uses adjudication only when the first two binary scores disagree. Each scoring sheet is checked against the source response and criterion during analysis. After an intentional response correction, generate fresh packets in a new directory and rescore the affected response. Unsupported notes require separate coding for secondary analysis.

## Compute the primary descriptive contrast

```sh
uv run --locked python scripts/study.py analyze .research-output/recall-private .research-output/scorers --seed 2026 --samples 10000
```

The JSON report gives scheduled participants, initial and follow-up date counts, seven-day completions and per-condition detail denominators. The primary analysis includes participants tested exactly seven calendar days later who have all three resolved details in both assisted conditions. Each person's condition score is the fraction of the three reserved details recalled accurately. The effect in percentage points is 100 times the mean within-person difference in score, personal minus lexical. A missing unaided score leaves an otherwise complete assisted pair eligible.

The interval uses the 2.5th and 97.5th percentiles of the bootstrap means. Each replicate samples complete participants with replacement and retains their paired scores. The report includes both condition means over these same participants, excluded counts by reason and the raw independent rater agreement numerator and denominator. Zero complete pairs yield an undefined effect. The interval requires at least two pairs. Few participants, repeated identical differences or selective attrition can produce a misleadingly narrow interval. The confirmatory analysis also needs the preregistered mixed model and planned missing-data sensitivity analyses. [Bootstrap method](https://doi.org/10.1214/ss/1177013815) · [Analysis protocol](evaluation.md)

## Rehearse with synthetic ratings

```sh
uv run --locked pytest -q tests/test_study.py
```

The worked test schedules six invented participants. Two have complete, on-time pairs with personal-minus-lexical differences of 100 and 0 percentage points. One personal item lacks a response. One lexical item lacks adjudication. One follow-up falls on day eight. One follow-up has no recorded date. The expected complete-pair mean is 50 percentage points, with a deliberately imprecise bootstrap interval spanning 0 to 100. The test also checks the allocation across 36 slots, key separation, missing observations and stale grades. These values are software test expectations. [Synthetic test](../tests/test_study.py)
