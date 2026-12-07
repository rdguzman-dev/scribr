# Excluded artifacts

This directory holds the WAVs and transcriptions from the original 40-example
human-baseline subset that are not part of the final 20-example subset. The
final subset keeps five examples per instrument and excludes:

- the two acoustic-guitar examples dropped for representativeness:
  `2848-acoustic_guitar` and `3648-acoustic_guitar`;
- the remaining untranscribed examples from the original 40-example subset.

The final subset's WAVs remain in `../artifacts/wav/`, its transcriptions in
`../transcriptions/`, and its timing log is `../timing.csv`. `timing.csv` here
contains only the excluded examples that have timing rows. The reference note
tables for all 40 examples remain in `../artifacts/reference/`.
