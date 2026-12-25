# Labeling clips

`draft` suggests every tag and leaves `viable` blank for a person. Rows with `label_by` = `ai_estimate` were judged by an
AI at the owner's request, with its confidence and reason beside them. Scores built on them partly measure the AI's own
reading. To redo one yourself, clear its `viable` cell and it comes back on the labeling page.
To test the AI's labels against your own, use "Check the AI's labels" on that page.

| viable | Use when the clip says |
|---|---|
| 1 | The trip worked under these conditions, even if it took effort |
| 0 | It failed badly, or the speaker says to skip it |
| 0.5 | Two credible, unsponsored sources conflict on the same destination, season and budget. Keep both clips |

1. **Judge what the speaker reports, not what you know about the climate.** Climate and holidays are already model
   inputs and affect `sample_weight`. If they also set the label, the model gets credit for reading its own inputs.
   Where a claim clashes with the facts, make a note and check the clip; don't quietly flip it.
2. **Don't look at sentiment first.** "I loved it, but never go in August" is 0 for summer.
3. **`season` is when the trip happened**, not the upload date. If you can't tell, drop the clip.
4. **Fix the suggested place, budget, style and friction tags.** They come from keyword rules and will be wrong at times:
   "no crowds at all" still suggests `crowds`.
5. **To drop a clip** (banter, ad read, anime talk), empty its `keep` cell.
6. Set `sponsored` to 1 if a tourism board, hotel or pass seller is involved, including as a guest.

7. Check every clip whose `destination_basis` is `inferred`: the place came from earlier speech or the title.
8. `season_basis` = `episode title` means the title gave the season, not the clip.
9. Rows with `label_from` already hold your earlier label.

Label about 50 clips twice, a week apart or with a friend, and report the agreement. It caps how good any model can look.
