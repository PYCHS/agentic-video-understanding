# Local feasibility study

Can the same 4-bit Qwen3-VL checkpoint complete a fixed 24-frame pass and
a budgeted, multi-round pass on medium and long videos on a 16 GB Mac?

Use revision `ead1408f75b618502df9a1d8e0950166bf0a2a0b` of
[Video-MME](https://huggingface.co/datasets/lmms-lab/Video-MME).
From the first ZIP archive, take the three smallest MP4s by uncompressed
file size in each of the medium and long strata. Use question 1 for each.
Alternate medium and long in ascending file size within each stratum.
Use short question 212-1 separately to debug the integration. Never score it
with the six paired questions.

| Medium | Long |
|---|---|
| 496-1 | 647-1 |
| 314-1 | 634-1 |
| 522-1 | 673-1 |

For every question, run Uniform-24 then Adaptive-24. Use the same model,
processor, 448 px long side, greedy generation and a 192-token output limit.
No sound or subtitles. Map one-based displayed frame numbers back to exact PTS
before eligibility checks. Every adaptive call resends all observations to date.
Count both unique frames and cumulative image presentations. Measure end-to-end
latency including video access, excluding model loading and file hashing.
Record rejections without retries. A failure is incorrect and stays in the
denominator. Compare the paired accuracy and report the token, frame and
latency costs. The first call can incur warm-up costs.

This convenience sample has no independent visual screening. Some questions
may require audio. File size can bias selection. The small sample supports
an integration check, not a ranking of methods. Keep this separate from the
proposed 100-question study and second-backbone sensitivity analysis.
