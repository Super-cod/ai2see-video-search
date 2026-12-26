# Stage 3 evaluation plan

The starting point is `ec904defddec853f71846b094b57599c91e2e563`. Before editing the retriever I ran its default search on the existing four-clip Stage 2 index with all 20 questions and the original videos available for refinement. See [predictions](../reports/stage3/baseline/answers.json), [statistics](../reports/stage3/baseline/run_stats.json) and [frames](../reports/stage3/baseline/contact_sheet.jpg). The first 13 answers reproduced exactly.

## Split for rejection

- Calibrate on Q02, Q03, Q04, Q07, Q11, Q14, Q15 and Q16. The first five have prior windows. Q14 describes a cyclist in the gym, while the cyclist appears outside. Q15 is the sign beside the left wall. Q16 requests a yellow school bus but the passing vehicle is white.
- Evaluate separately on Q01, Q05, Q06, Q08, Q09, Q10, Q12, Q13 and Q17 through Q20. The eight old positives were used to develop Stage 2 retrieval. The final four are fresh for this rejection experiment. All question texts are known and all use familiar videos. This is a split by question, not by recording.
- Inspect the clips for presence and record acceptable positive intervals before inspecting the new decisions. Freeze the rule before scoring the evaluation set. Count absent requests rejected, positive requests refused and positive hits inside their windows separately. A wrong timestamp on a real event is a localization error.

## Motivation

The gym query scored 0.3234 even though it lacks the rider. The genuine seated person scored 0.2658. A cutoff on the final rank alone cannot separate those two examples. Test whether the proposed scene also supports the subject separately, and whether a requested color loses to a competing description. Pose bonuses and the extra refinement samples should stay out of this decision.
