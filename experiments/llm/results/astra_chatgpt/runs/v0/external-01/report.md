# Llm chatgpt report

## Metadata

| Field | Value |
| --- | --- |
| Git commit | 3c2ee78923b5324b9b55609cbf51660082e6f8ad |
| Python | 3.13.9 |
| Tempo (BPM) | 120.0 |
| Examples evaluated | 20 |
| scribr | 0.1.0 |
| mir_eval | 0.8.2 |
| SoundFont SHA-256 | 9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe |
| SoundFont path | GeneralUser-GS.sf2 |
| Onset tolerance (s) | 0.05 |
| Pitch tolerance (cents) | 50.0 |
| Offset ratio | 0.2 |
| Offset min tolerance (s) | 0.05 |

## Overall metrics

| Metric | Score |
| --- | --- |
| F-measure_no_offset | 0.7607 |
| Precision_no_offset | 0.7635 |
| Recall_no_offset | 0.7581 |
| Average_Overlap_Ratio_no_offset | 0.8422 |
| Onset_F-measure | 0.9962 |
| Onset_Precision | 0.9982 |
| Onset_Recall | 0.9943 |
| F-measure | 0.7438 |
| Precision | 0.7463 |
| Recall | 0.7415 |
| Average_Overlap_Ratio | 0.8500 |
| Offset_F-measure | 0.9851 |
| Offset_Precision | 0.9869 |
| Offset_Recall | 0.9834 |

Offset-aware metrics are noisier because synthesized instrument release tails should not be transcribed as notes.

## Per-instrument metrics

Per-instrument means are based on 5 examples each.

| Instrument | N | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| electric_guitar | 5 | 0.4167 | 0.4167 | 0.4167 | 0.6000 | 0.9964 | 0.9929 | 1.0000 | 0.4167 | 0.4167 | 0.4167 | 0.6000 | 0.9964 | 0.9929 | 1.0000 |
| piano | 5 | 0.9500 | 0.9531 | 0.9469 | 0.9742 | 0.9968 | 1.0000 | 0.9938 | 0.8992 | 0.9015 | 0.8969 | 1.0000 | 0.9524 | 0.9548 | 0.9500 |
| violin | 5 | 0.7430 | 0.7510 | 0.7355 | 0.7945 | 0.9915 | 1.0000 | 0.9835 | 0.7261 | 0.7336 | 0.7190 | 0.8000 | 0.9915 | 1.0000 | 0.9835 |
| acoustic_guitar | 5 | 0.9333 | 0.9333 | 0.9333 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9333 | 0.9333 | 0.9333 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Examples

| Example | Instrument | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall | Off-grid onsets | Off-grid offsets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 819-electric_guitar | electric_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 8024-piano | piano | 0.8750 | 0.8750 | 0.8750 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8750 | 0.8750 | 0.8750 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 3358-violin | violin | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 13825-violin | violin | 0.7475 | 0.7551 | 0.7400 | 0.9946 | 0.9899 | 1.0000 | 0.9800 | 0.7273 | 0.7347 | 0.7200 | 1.0000 | 0.9899 | 1.0000 | 0.9800 | 0 | 0 |
| 1041-piano | piano | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 976-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 3070-electric_guitar | electric_guitar | 0.2500 | 0.2500 | 0.2500 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2500 | 0.2500 | 0.2500 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 7164-violin | violin | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 7623-piano | piano | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 16559-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 869-violin | violin | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 6515-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 21295-electric_guitar | electric_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 17856-violin | violin | 0.9677 | 1.0000 | 0.9375 | 0.9778 | 0.9677 | 1.0000 | 0.9375 | 0.9032 | 0.9333 | 0.8750 | 1.0000 | 0.9677 | 1.0000 | 0.9375 | 0 | 0 |
| 13746-piano | piano | 0.8906 | 0.8906 | 0.8906 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8906 | 0.8906 | 0.8906 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 9115-piano | piano | 0.9841 | 1.0000 | 0.9688 | 0.8710 | 0.9841 | 1.0000 | 0.9688 | 0.7302 | 0.7419 | 0.7188 | 1.0000 | 0.7619 | 0.7742 | 0.7500 | 0 | 0 |
| 212-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 5094-electric_guitar | electric_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9818 | 0.9643 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.9818 | 0.9643 | 1.0000 | 0 | 0 |
| 3349-acoustic_guitar | acoustic_guitar | 0.6667 | 0.6667 | 0.6667 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.6667 | 0.6667 | 0.6667 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 3039-electric_guitar | electric_guitar | 0.8333 | 0.8333 | 0.8333 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8333 | 0.8333 | 0.8333 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
