# Reset learned choices for an activity

An owner can record when an activity's preferences have changed. A reset starts a new period of choices for one activity and one use, either recall or creation. The earlier choices stay in the encrypted vault. The source experiences, their reported reactions, and their grants stay available under the current permissions. [Model specification](model.md#fit-an-activity-from-owner-feedback)

In the desktop **Personal activity** panel, enter the activity, select recall or creation, and choose **Reset learned choices**. Review the scope in the confirmation. Use **Find evidence** to review the new fit and make comparisons for the new period. The result identifies the active reset. If the vault changes while confirmation is open, reopen the confirmation against the refreshed vault.

The terminal workflow previews the context, purpose, and count of stored comparisons in the current period. The count describes saved history. An individual query still checks whether each comparison has current permitted sources. Copy the confirmation value from the preview to apply that action to the same vault and revision.

```sh
uv run aitwin reset-preferences --context "illustrating my walks" --purpose create
uv run aitwin reset-preferences --context "illustrating my walks" --purpose create --confirm CONFIRMATION_FROM_PREVIEW
uv run aitwin journey "forest stream" --context "illustrating my walks" --purpose create --teach
```

The **Library** lists resets alongside the record history. Select a reset, choose **Forget selected…**, and confirm **Forget preference reset**. The terminal equivalent is `aitwin forget RESET_ID`. The most recent remaining reset controls the fit. Earlier comparisons become available again when they fall in the resulting period and their sources remain eligible. A historical `journey --before` considers only resets and choices before its cutoff. In a blinded comparison, the private facilitator key carries the active reset for the personal image.

Version 0.12 can open the vault and shows a reset as an activity choice. Use version 0.13 or later to fit choices within the new period and review the record as a reset.

A [choice review](preference-review.md) can also offer to retain the latest three eligible comparisons after three disagreements. This option records the reset now and stores a separate `retain_from` timestamp. Clients from 0.13 through 0.27 interpret this marker as a full reset. Use 0.28 or later to preserve the three choices in the fit.

## Why the owner records a reset

Preferences can change over time. Recency weighting continues to combine older and newer choices as the new feedback accumulates. This project gives owners a direct way to mark a change for an activity, and lets them undo the marker. The reset is an owner action with an auditable timestamp. [Temporal preference modeling](https://doi.org/10.1145/1557019.1557072) · [Human-AI interaction guidelines](https://www.microsoft.com/en-us/research/project/guidelines-for-human-ai-interaction/)

## Reproduce the synthetic check

The verifier assigns opposite starting orientations to two synthetic owners. Each owner makes twelve choices in their original direction and three choices in the other direction. The earlier direction still carries 74.3% of the fitted weight. After the owner records a reset, the held-out creation matches the same-seed feedback-free PNG byte for byte. One subsequent choice gives the new direction 68.4% of the fitted weight and shifts the held-out image in that direction. The verifier checks historical replay, undo, effects on the other activity and purpose, ordinary reaction scoring, and blinding. All 28 checks passed in the recorded run. These are software behavior checks with synthetic choices. [Recorded results](../research/preference-reset-results.json)

```sh
uv run --locked python scripts/verify_preference_reset.py --check
```
