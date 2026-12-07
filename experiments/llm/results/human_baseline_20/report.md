# Llm qwen report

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
| F-measure_no_offset | 0.0917 |
| Precision_no_offset | 0.1181 |
| Recall_no_offset | 0.0794 |
| Average_Overlap_Ratio_no_offset | 0.4539 |
| Onset_F-measure | 0.4222 |
| Onset_Precision | 0.5391 |
| Onset_Recall | 0.3658 |
| F-measure | 0.0420 |
| Precision | 0.0538 |
| Recall | 0.0359 |
| Average_Overlap_Ratio | 0.2500 |
| Offset_F-measure | 0.4011 |
| Offset_Precision | 0.5094 |
| Offset_Recall | 0.3500 |

Offset-aware metrics are noisier because synthesized instrument release tails should not be transcribed as notes.

## Per-instrument metrics

Per-instrument means are based on 5 examples each.

| Instrument | N | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| electric_guitar | 5 | 0.0805 | 0.1079 | 0.0672 | 0.5833 | 0.4764 | 0.6121 | 0.4052 | 0.0324 | 0.0489 | 0.0243 | 0.4000 | 0.5053 | 0.6460 | 0.4323 |
| piano | 5 | 0.1268 | 0.1586 | 0.1094 | 0.5000 | 0.4077 | 0.4977 | 0.3563 | 0.1122 | 0.1413 | 0.0969 | 0.4000 | 0.4004 | 0.4890 | 0.3500 |
| violin | 5 | 0.0926 | 0.1321 | 0.0788 | 0.4083 | 0.3416 | 0.5181 | 0.2791 | 0.0235 | 0.0250 | 0.0222 | 0.2000 | 0.3214 | 0.4941 | 0.2612 |
| acoustic_guitar | 5 | 0.0671 | 0.0737 | 0.0620 | 0.3238 | 0.4629 | 0.5287 | 0.4226 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3772 | 0.4085 | 0.3564 |

## Examples

| Example | Instrument | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall | Off-grid onsets | Off-grid offsets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 819-electric_guitar | electric_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5231 | 0.5152 | 0.5312 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5231 | 0.5152 | 0.5312 | 0 | 0 |
| 8024-piano | piano | 0.2903 | 0.3000 | 0.2812 | 1.0000 | 0.9355 | 0.9667 | 0.9062 | 0.2903 | 0.3000 | 0.2812 | 1.0000 | 0.9355 | 0.9667 | 0.9062 | 0 | 0 |
| 3358-violin | violin | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 13825-violin | violin | 0.0533 | 0.0800 | 0.0400 | 0.3750 | 0.4533 | 0.6800 | 0.3400 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4267 | 0.6400 | 0.3200 | 0 | 0 |
| 1041-piano | piano | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 976-acoustic_guitar | acoustic_guitar | 0.0909 | 0.0909 | 0.0909 | 0.5000 | 0.3636 | 0.3636 | 0.3636 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3636 | 0.3636 | 0.3636 | 0 | 0 |
| 3070-electric_guitar | electric_guitar | 0.1250 | 0.1250 | 0.1250 | 0.6667 | 0.1250 | 0.1250 | 0.1250 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2500 | 0.2500 | 0.2500 | 0 | 0 |
| 7164-violin | violin | 0.1000 | 0.2500 | 0.0625 | 0.2500 | 0.4000 | 1.0000 | 0.2500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4000 | 1.0000 | 0.2500 | 0 | 0 |
| 7623-piano | piano | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 16559-acoustic_guitar | acoustic_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5806 | 0.8182 | 0.4500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1935 | 0.2727 | 0.1500 | 0 | 0 |
| 869-violin | violin | 0.1765 | 0.1875 | 0.1667 | 0.8333 | 0.5882 | 0.6250 | 0.5556 | 0.1176 | 0.1250 | 0.1111 | 1.0000 | 0.6471 | 0.6875 | 0.6111 | 0 | 0 |
| 6515-acoustic_guitar | acoustic_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4615 | 0.4615 | 0.4615 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4615 | 0.4615 | 0.4615 | 0 | 0 |
| 21295-electric_guitar | electric_guitar | 0.0488 | 0.0588 | 0.0417 | 0.5000 | 0.6341 | 0.7647 | 0.5417 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6341 | 0.7647 | 0.5417 | 0 | 0 |
| 17856-violin | violin | 0.1333 | 0.1429 | 0.1250 | 0.5833 | 0.2667 | 0.2857 | 0.2500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1333 | 0.1429 | 0.1250 | 0 | 0 |
| 13746-piano | piano | 0.2708 | 0.4062 | 0.2031 | 1.0000 | 0.6667 | 1.0000 | 0.5000 | 0.2708 | 0.4062 | 0.2031 | 1.0000 | 0.6667 | 1.0000 | 0.5000 | 0 | 0 |
| 9115-piano | piano | 0.0727 | 0.0870 | 0.0625 | 0.5000 | 0.4364 | 0.5217 | 0.3750 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4000 | 0.4783 | 0.3438 | 0 | 0 |
| 212-acoustic_guitar | acoustic_guitar | 0.0541 | 0.0556 | 0.0526 | 0.5714 | 0.4324 | 0.4444 | 0.4211 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4865 | 0.5000 | 0.4737 | 0 | 0 |
| 5094-electric_guitar | electric_guitar | 0.0952 | 0.1333 | 0.0741 | 1.0000 | 0.6667 | 0.9333 | 0.5185 | 0.0952 | 0.1333 | 0.0741 | 1.0000 | 0.6190 | 0.8667 | 0.4815 | 0 | 0 |
| 3349-acoustic_guitar | acoustic_guitar | 0.1905 | 0.2222 | 0.1667 | 0.5476 | 0.4762 | 0.5556 | 0.4167 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3810 | 0.4444 | 0.3333 | 0 | 0 |
| 3039-electric_guitar | electric_guitar | 0.1333 | 0.2222 | 0.0952 | 0.7500 | 0.4333 | 0.7222 | 0.3095 | 0.0667 | 0.1111 | 0.0476 | 1.0000 | 0.5000 | 0.8333 | 0.3571 | 0 | 0 |
