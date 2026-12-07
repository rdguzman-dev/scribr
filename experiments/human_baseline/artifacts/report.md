# Human baseline report

## Metadata

| Field | Value |
| --- | --- |
| Git commit | 0ff7b6ef184070dd4b1900b1857e02c2c7b2364c |
| Python | 3.13.11 |
| scribr | 0.1.0 |
| mir_eval | 0.8.2 |
| Tempo (BPM) | 120.0 |
| Onset tolerance (s) | 0.05 |
| Pitch tolerance (cents) | 50.0 |
| Offset ratio | 0.2 |
| Offset min tolerance (s) | 0.05 |
| SoundFont SHA-256 | 9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe |
| SoundFont path | n/a |
| Examples evaluated | 20 |

## Overall metrics

| Metric | Score |
| --- | --- |
| F-measure_no_offset | 0.9033 |
| Precision_no_offset | 0.9025 |
| Recall_no_offset | 0.9042 |
| Average_Overlap_Ratio_no_offset | 0.9831 |
| Onset_F-measure | 0.9932 |
| Onset_Precision | 0.9923 |
| Onset_Recall | 0.9941 |
| F-measure | 0.8722 |
| Precision | 0.8714 |
| Recall | 0.8731 |
| Average_Overlap_Ratio | 1.0000 |
| Offset_F-measure | 0.9656 |
| Offset_Precision | 0.9647 |
| Offset_Recall | 0.9665 |

Offset-aware metrics are noisier because synthesized instrument release tails should not be transcribed as notes.

## Per-instrument metrics

Per-instrument means are based on 5 examples each.

| Instrument | N | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| electric_guitar | 5 | 0.9093 | 0.9093 | 0.9093 | 0.9859 | 1.0000 | 1.0000 | 1.0000 | 0.8897 | 0.8897 | 0.8897 | 1.0000 | 0.9730 | 0.9730 | 0.9730 |
| piano | 5 | 0.9030 | 0.9016 | 0.9045 | 0.9683 | 0.9984 | 0.9969 | 1.0000 | 0.8482 | 0.8467 | 0.8497 | 1.0000 | 0.9373 | 0.9358 | 0.9389 |
| violin | 5 | 0.8164 | 0.8145 | 0.8182 | 0.9918 | 0.9744 | 0.9725 | 0.9764 | 0.7970 | 0.7952 | 0.7989 | 1.0000 | 0.9826 | 0.9807 | 0.9846 |
| acoustic_guitar | 5 | 0.9846 | 0.9846 | 0.9846 | 0.9864 | 1.0000 | 1.0000 | 1.0000 | 0.9541 | 0.9541 | 0.9541 | 1.0000 | 0.9695 | 0.9695 | 0.9695 |

## Examples

| Example | Instrument | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall | Off-grid onsets | Off-grid offsets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 819-electric_guitar | electric_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 8024-piano | piano | 0.8438 | 0.8438 | 0.8438 | 0.9907 | 1.0000 | 1.0000 | 1.0000 | 0.8125 | 0.8125 | 0.8125 | 1.0000 | 0.9688 | 0.9688 | 0.9688 | 0 | 0 |
| 3358-violin | violin | 0.7692 | 0.7692 | 0.7692 | 0.9750 | 1.0000 | 1.0000 | 1.0000 | 0.6923 | 0.6923 | 0.6923 | 1.0000 | 0.9231 | 0.9231 | 0.9231 | 0 | 0 |
| 13825-violin | violin | 0.9307 | 0.9216 | 0.9400 | 0.9840 | 0.9901 | 0.9804 | 1.0000 | 0.9109 | 0.9020 | 0.9200 | 1.0000 | 0.9901 | 0.9804 | 1.0000 | 0 | 0 |
| 1041-piano | piano | 0.9444 | 0.9444 | 0.9444 | 0.9706 | 1.0000 | 1.0000 | 1.0000 | 0.8889 | 0.8889 | 0.8889 | 1.0000 | 0.9444 | 0.9444 | 0.9444 | 0 | 0 |
| 976-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 3070-electric_guitar | electric_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 7164-violin | violin | 0.5000 | 0.5000 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.5000 | 0.5000 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 7623-piano | piano | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 16559-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 0.9583 | 1.0000 | 1.0000 | 1.0000 | 0.9000 | 0.9000 | 0.9000 | 1.0000 | 0.9000 | 0.9000 | 0.9000 | 0 | 0 |
| 869-violin | violin | 0.9444 | 0.9444 | 0.9444 | 1.0000 | 0.9444 | 0.9444 | 0.9444 | 0.9444 | 0.9444 | 0.9444 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 6515-acoustic_guitar | acoustic_guitar | 0.9231 | 0.9231 | 0.9231 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9231 | 0.9231 | 0.9231 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 21295-electric_guitar | electric_guitar | 0.9167 | 0.9167 | 0.9167 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9167 | 0.9167 | 0.9167 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 17856-violin | violin | 0.9375 | 0.9375 | 0.9375 | 1.0000 | 0.9375 | 0.9375 | 0.9375 | 0.9375 | 0.9375 | 0.9375 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 13746-piano | piano | 0.9457 | 0.9385 | 0.9531 | 1.0000 | 0.9922 | 0.9846 | 1.0000 | 0.9457 | 0.9385 | 0.9531 | 1.0000 | 0.9922 | 0.9846 | 1.0000 | 0 | 0 |
| 9115-piano | piano | 0.7812 | 0.7812 | 0.7812 | 0.8800 | 1.0000 | 1.0000 | 1.0000 | 0.5938 | 0.5938 | 0.5938 | 1.0000 | 0.7812 | 0.7812 | 0.7812 | 0 | 0 |
| 212-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 0.9737 | 1.0000 | 1.0000 | 1.0000 | 0.9474 | 0.9474 | 0.9474 | 1.0000 | 0.9474 | 0.9474 | 0.9474 | 0 | 0 |
| 5094-electric_guitar | electric_guitar | 0.6296 | 0.6296 | 0.6296 | 0.9412 | 1.0000 | 1.0000 | 1.0000 | 0.5556 | 0.5556 | 0.5556 | 1.0000 | 0.8889 | 0.8889 | 0.8889 | 0 | 0 |
| 3349-acoustic_guitar | acoustic_guitar | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| 3039-electric_guitar | electric_guitar | 1.0000 | 1.0000 | 1.0000 | 0.9881 | 1.0000 | 1.0000 | 1.0000 | 0.9762 | 0.9762 | 0.9762 | 1.0000 | 0.9762 | 0.9762 | 0.9762 | 0 | 0 |
