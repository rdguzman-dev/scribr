# Llm chatgpt report

## Metadata

| Field | Value |
| --- | --- |
| Git commit | ed68a71afe06bfc229f6e14a02cc125abfa1f2ab |
| Python | 3.13.16 |
| Tempo (BPM) | 120.0 |
| Examples evaluated | 20 |
| scribr | 0.1.0 |
| mir_eval | 0.8.2 |
| SoundFont SHA-256 | 9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe |
| SoundFont path | n/a |
| Onset tolerance (s) | 0.05 |
| Pitch tolerance (cents) | 50.0 |
| Offset ratio | 0.2 |
| Offset min tolerance (s) | 0.05 |

## Overall metrics

| Metric | Score |
| --- | --- |
| F-measure_no_offset | 0.7906 |
| Precision_no_offset | 0.8322 |
| Recall_no_offset | 0.7716 |
| Average_Overlap_Ratio_no_offset | 0.8990 |
| Onset_F-measure | 0.9521 |
| Onset_Precision | 0.9967 |
| Onset_Recall | 0.9309 |
| F-measure | 0.7411 |
| Precision | 0.7631 |
| Recall | 0.7295 |
| Average_Overlap_Ratio | 0.9500 |
| Offset_F-measure | 0.9491 |
| Offset_Precision | 0.9938 |
| Offset_Recall | 0.9277 |

Offset-aware metrics are noisier because synthesized instrument release tails should not be transcribed as notes.

## Per-instrument metrics

Per-instrument means are based on 5 examples each.

| Instrument | N | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| electric_guitar | 5 | 0.5778 | 0.6033 | 0.5595 | 0.7348 | 0.9667 | 1.0000 | 0.9429 | 0.5111 | 0.5233 | 0.5024 | 0.8000 | 0.9667 | 1.0000 | 0.9429 |
| piano | 5 | 0.8878 | 1.0000 | 0.8562 | 0.9002 | 0.8878 | 1.0000 | 0.8562 | 0.8140 | 0.8639 | 0.8000 | 1.0000 | 0.8628 | 0.9750 | 0.8313 |
| violin | 5 | 0.7801 | 0.7980 | 0.7640 | 0.9855 | 0.9679 | 0.9867 | 0.9510 | 0.7502 | 0.7665 | 0.7355 | 1.0000 | 0.9808 | 1.0000 | 0.9635 |
| acoustic_guitar | 5 | 0.9166 | 0.9273 | 0.9067 | 0.9757 | 0.9862 | 1.0000 | 0.9733 | 0.8890 | 0.8986 | 0.8800 | 1.0000 | 0.9862 | 1.0000 | 0.9733 |

## Examples

| Example | Instrument | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall | Off-grid onsets | Off-grid offsets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 819-electric_guitar | electric_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 8024-piano | piano | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 3358-violin | violin | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 13825-violin | violin | 0.8723 | 0.9318 | 0.8200 | 0.9512 | 0.9362 | 1.0000 | 0.8800 | 0.7872 | 0.8409 | 0.7400 | 1.0000 | 0.9362 | 1.0000 | 0.8800 | 0 | 0 |
| 1041-piano | piano | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 976-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 3070-electric_guitar | electric_guitar | 0.2500 | 0.2500 | 0.2500 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2500 | 0.2500 | 0.2500 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 7164-violin | violin | 0.1250 | 0.1250 | 0.1250 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.1250 | 0.1250 | 0.1250 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 7623-piano | piano | 1.0000 | 1.0000 | 1.0000 | 0.9375 | 1.0000 | 1.0000 | 1.0000 | 0.8750 | 0.8750 | 0.8750 | 1.0000 | 0.8750 | 0.8750 | 0.8750 | 0 | 0 |
| 16559-acoustic_guitar | acoustic_guitar | 0.9744 | 1.0000 | 0.9500 | 0.9737 | 0.9744 | 1.0000 | 0.9500 | 0.9231 | 0.9474 | 0.9000 | 1.0000 | 0.9744 | 1.0000 | 0.9500 | 0 | 0 |
| 869-violin | violin | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 6515-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 21295-electric_guitar | electric_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 17856-violin | violin | 0.9032 | 0.9333 | 0.8750 | 0.9762 | 0.9032 | 0.9333 | 0.8750 | 0.8387 | 0.8667 | 0.8125 | 1.0000 | 0.9677 | 1.0000 | 0.9375 | 0 | 0 |
| 13746-piano | piano | 0.4390 | 1.0000 | 0.2812 | 0.5637 | 0.4390 | 1.0000 | 0.2812 | 0.1951 | 0.4444 | 0.1250 | 1.0000 | 0.4390 | 1.0000 | 0.2812 | 0 | 0 |
| 9115-piano | piano | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 212-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 5094-electric_guitar | electric_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 3349-acoustic_guitar | acoustic_guitar | 0.6087 | 0.6364 | 0.5833 | 0.9048 | 0.9565 | 1.0000 | 0.9167 | 0.5217 | 0.5455 | 0.5000 | 1.0000 | 0.9565 | 1.0000 | 0.9167 | 0 | 0 |
| 3039-electric_guitar | electric_guitar | 0.6389 | 0.7667 | 0.5476 | 0.6739 | 0.8333 | 1.0000 | 0.7143 | 0.3056 | 0.3667 | 0.2619 | 1.0000 | 0.8333 | 1.0000 | 0.7143 | 0 | 0 |
