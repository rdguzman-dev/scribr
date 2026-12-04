# Llm qwen report

## Metadata

| Field | Value |
| --- | --- |
| Git commit | 29ffd5b97e12ff74c4249ea20500dc1213d262a7 |
| Python | 3.13.15 |
| scribr | 0.1.0 |
| mir_eval | 0.8.2 |
| Tempo (BPM) | 120.0 |
| Onset tolerance (s) | 0.05 |
| Pitch tolerance (cents) | 50.0 |
| Offset ratio | 0.2 |
| Offset min tolerance (s) | 0.05 |
| SoundFont SHA-256 | 9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe |
| SoundFont path | /Users/sharayhbadar/Downloads/GeneralUser-GS/GeneralUser-GS.sf2 |
| Examples evaluated | 40 |

## Overall metrics

| Metric | Score |
| --- | --- |
| F-measure_no_offset | 0.0836 |
| Precision_no_offset | 0.1087 |
| Recall_no_offset | 0.0725 |
| Average_Overlap_Ratio_no_offset | 0.3658 |
| Onset_F-measure | 0.3483 |
| Onset_Precision | 0.4584 |
| Onset_Recall | 0.2979 |
| F-measure | 0.0367 |
| Precision | 0.0472 |
| Recall | 0.0314 |
| Average_Overlap_Ratio | 0.2750 |
| Offset_F-measure | 0.3341 |
| Offset_Precision | 0.4399 |
| Offset_Recall | 0.2863 |

Offset-aware metrics are noisier because synthesized instrument release tails should not be transcribed as notes.

## Per-instrument metrics

Per-instrument means are based on 10 examples each.

| Instrument | N | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| piano | 10 | 0.0801 | 0.1043 | 0.0672 | 0.3500 | 0.3444 | 0.4688 | 0.2844 | 0.0728 | 0.0956 | 0.0609 | 0.3000 | 0.3408 | 0.4645 | 0.2812 |
| acoustic_guitar | 10 | 0.0676 | 0.0806 | 0.0590 | 0.3119 | 0.4195 | 0.4877 | 0.3756 | 0.0170 | 0.0219 | 0.0140 | 0.2000 | 0.3668 | 0.4180 | 0.3328 |
| electric_guitar | 10 | 0.0685 | 0.0831 | 0.0611 | 0.3917 | 0.3284 | 0.3991 | 0.2901 | 0.0215 | 0.0300 | 0.0172 | 0.3000 | 0.3500 | 0.4230 | 0.3112 |
| violin | 10 | 0.1183 | 0.1669 | 0.1028 | 0.4095 | 0.3011 | 0.4780 | 0.2416 | 0.0354 | 0.0413 | 0.0334 | 0.3000 | 0.2788 | 0.4542 | 0.2202 |

## Examples

| Example | Instrument | F-measure_no_offset | Precision_no_offset | Recall_no_offset | Average_Overlap_Ratio_no_offset | Onset_F-measure | Onset_Precision | Onset_Recall | F-measure | Precision | Recall | Average_Overlap_Ratio | Offset_F-measure | Offset_Precision | Offset_Recall | Off-grid onsets | Off-grid offsets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20952-piano | piano | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5455 | 1.0000 | 0.3750 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5455 | 1.0000 | 0.3750 | 0 | 0 |
| 3648-acoustic_guitar | acoustic_guitar | 0.2500 | 0.3125 | 0.2083 | 0.7500 | 0.6000 | 0.7500 | 0.5000 | 0.1250 | 0.1562 | 0.1042 | 1.0000 | 0.6000 | 0.7500 | 0.5000 | 0 | 0 |
| 819-electric_guitar | electric_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5231 | 0.5152 | 0.5312 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5231 | 0.5152 | 0.5312 | 0 | 0 |
| 9012-violin | violin | 0.4242 | 0.4118 | 0.4375 | 0.7619 | 0.4242 | 0.4118 | 0.4375 | 0.1818 | 0.1765 | 0.1875 | 1.0000 | 0.3030 | 0.2941 | 0.3125 | 0 | 0 |
| 8024-piano | piano | 0.2903 | 0.3000 | 0.2812 | 1.0000 | 0.9355 | 0.9667 | 0.9062 | 0.2903 | 0.3000 | 0.2812 | 1.0000 | 0.9355 | 0.9667 | 0.9062 | 0 | 0 |
| 7314-acoustic_guitar | acoustic_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5833 | 0.6087 | 0.5600 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5217 | 0.4800 | 0 | 0 |
| 4572-electric_guitar | electric_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 3358-violin | violin | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 17870-piano | piano | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 2848-acoustic_guitar | acoustic_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 19349-electric_guitar | electric_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 13825-violin | violin | 0.0533 | 0.0800 | 0.0400 | 0.3750 | 0.4533 | 0.6800 | 0.3400 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4267 | 0.6400 | 0.3200 | 0 | 0 |
| 1041-piano | piano | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 976-acoustic_guitar | acoustic_guitar | 0.0909 | 0.0909 | 0.0909 | 0.5000 | 0.3636 | 0.3636 | 0.3636 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3636 | 0.3636 | 0.3636 | 0 | 0 |
| 3070-electric_guitar | electric_guitar | 0.1250 | 0.1250 | 0.1250 | 0.6667 | 0.1250 | 0.1250 | 0.1250 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2500 | 0.2500 | 0.2500 | 0 | 0 |
| 7164-violin | violin | 0.1000 | 0.2500 | 0.0625 | 0.2500 | 0.4000 | 1.0000 | 0.2500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4000 | 1.0000 | 0.2500 | 0 | 0 |
| 7623-piano | piano | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 16559-acoustic_guitar | acoustic_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5806 | 0.8182 | 0.4500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1935 | 0.2727 | 0.1500 | 0 | 0 |
| 19726-electric_guitar | electric_guitar | 0.1250 | 0.1250 | 0.1250 | 0.3333 | 0.3750 | 0.3750 | 0.3750 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 | 0.5000 | 0 | 0 |
| 869-violin | violin | 0.1765 | 0.1875 | 0.1667 | 0.8333 | 0.5882 | 0.6250 | 0.5556 | 0.1176 | 0.1250 | 0.1111 | 1.0000 | 0.6471 | 0.6875 | 0.6111 | 0 | 0 |
| 18390-piano | piano | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1935 | 0.2000 | 0.1875 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1935 | 0.2000 | 0.1875 | 0 | 0 |
| 6515-acoustic_guitar | acoustic_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4615 | 0.4615 | 0.4615 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4615 | 0.4615 | 0.4615 | 0 | 0 |
| 21295-electric_guitar | electric_guitar | 0.0488 | 0.0588 | 0.0417 | 0.5000 | 0.6341 | 0.7647 | 0.5417 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.6341 | 0.7647 | 0.5417 | 0 | 0 |
| 17856-violin | violin | 0.1333 | 0.1429 | 0.1250 | 0.5833 | 0.2667 | 0.2857 | 0.2500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1333 | 0.1429 | 0.1250 | 0 | 0 |
| 13746-piano | piano | 0.2708 | 0.4062 | 0.2031 | 1.0000 | 0.6667 | 1.0000 | 0.5000 | 0.2708 | 0.4062 | 0.2031 | 1.0000 | 0.6667 | 1.0000 | 0.5000 | 0 | 0 |
| 7223-acoustic_guitar | acoustic_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4242 | 0.5000 | 0.3684 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3636 | 0.4286 | 0.3158 | 0 | 0 |
| 14719-electric_guitar | electric_guitar | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 19309-violin | violin | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 9115-piano | piano | 0.0727 | 0.0870 | 0.0625 | 0.5000 | 0.4364 | 0.5217 | 0.3750 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4000 | 0.4783 | 0.3438 | 0 | 0 |
| 212-acoustic_guitar | acoustic_guitar | 0.0541 | 0.0556 | 0.0526 | 0.5714 | 0.4324 | 0.4444 | 0.4211 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4865 | 0.5000 | 0.4737 | 0 | 0 |
| 5231-electric_guitar | electric_guitar | 0.1579 | 0.1667 | 0.1500 | 0.6667 | 0.5263 | 0.5556 | 0.5000 | 0.0526 | 0.0556 | 0.0500 | 1.0000 | 0.4737 | 0.5000 | 0.4500 | 0 | 0 |
| 13848-violin | violin | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 11149-piano | piano | 0.1667 | 0.2500 | 0.1250 | 1.0000 | 0.6667 | 1.0000 | 0.5000 | 0.1667 | 0.2500 | 0.1250 | 1.0000 | 0.6667 | 1.0000 | 0.5000 | 0 | 0 |
| 9105-acoustic_guitar | acoustic_guitar | 0.0909 | 0.1250 | 0.0714 | 0.7500 | 0.2727 | 0.3750 | 0.2143 | 0.0455 | 0.0625 | 0.0357 | 1.0000 | 0.3182 | 0.4375 | 0.2500 | 0 | 0 |
| 5094-electric_guitar | electric_guitar | 0.0952 | 0.1333 | 0.0741 | 1.0000 | 0.6667 | 0.9333 | 0.5185 | 0.0952 | 0.1333 | 0.0741 | 1.0000 | 0.6190 | 0.8667 | 0.4815 | 0 | 0 |
| 7055-violin | violin | 0.1081 | 0.2222 | 0.0714 | 0.8750 | 0.3784 | 0.7778 | 0.2500 | 0.0541 | 0.1111 | 0.0357 | 1.0000 | 0.3784 | 0.7778 | 0.2500 | 0 | 0 |
| 11029-piano | piano | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| 3349-acoustic_guitar | acoustic_guitar | 0.1905 | 0.2222 | 0.1667 | 0.5476 | 0.4762 | 0.5556 | 0.4167 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3810 | 0.4444 | 0.3333 | 0 | 0 |
| 3039-electric_guitar | electric_guitar | 0.1333 | 0.2222 | 0.0952 | 0.7500 | 0.4333 | 0.7222 | 0.3095 | 0.0667 | 0.1111 | 0.0476 | 1.0000 | 0.5000 | 0.8333 | 0.3571 | 0 | 0 |
| 12449-violin | violin | 0.1875 | 0.3750 | 0.1250 | 0.4167 | 0.5000 | 1.0000 | 0.3333 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 1.0000 | 0.3333 | 0 | 0 |

## Parse errors

- `4572-electric_guitar`: Qwen request timed out or lost its connection after 1 attempt(s)
- `3358-violin`: Qwen request timed out or lost its connection after 1 attempt(s)
- `17870-piano`: Qwen request timed out or lost its connection after 1 attempt(s)
- `2848-acoustic_guitar`: Qwen request timed out or lost its connection after 1 attempt(s)
- `19349-electric_guitar`: Qwen request timed out or lost its connection after 1 attempt(s)
- `1041-piano`: Qwen request timed out or lost its connection after 1 attempt(s)
- `7623-piano`: Qwen request timed out or lost its connection after 1 attempt(s)
- `14719-electric_guitar`: Qwen request timed out or lost its connection after 1 attempt(s)
- `19309-violin`: Qwen request timed out or lost its connection after 1 attempt(s)
- `13848-violin`: Qwen request timed out or lost its connection after 1 attempt(s)
- `11029-piano`: Qwen request timed out or lost its connection after 1 attempt(s)
