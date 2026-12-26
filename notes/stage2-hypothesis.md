# Before implementing the Stage 2 change

The frozen run used a0851d1c2b772ffa639785b4111a40f0717fac34 with all four clips and all 13 questions. See [the saved answers](../reports/stage2/baseline/answers.json).

Q11 returned V1 at 53.50 s. The waiting room contains dark clothes and bags but lacks the requested interaction. In the original V4 sequence a person wearing a dark jacket and bright shoes lowers a bag, bends over it from roughly 26 to 35 seconds, then straightens. The person occupies only a fraction of the image. A 224 px global representation may match clothing and luggage on different people without binding the action to either.

Prediction before testing the change: a region centered on a detected person plus a posture cue for bending should promote V4 over V1 and put at least one 26-35 s frame in the top five for Q11. A risk is that pose estimation misses people bent far forward. Region crops can also lose global context. Compare the same 480 sampled frames, including all earlier queries. Keep the original checks for Q01-Q05 unchanged.

The evaluation windows are local visual judgments made with AI assistance after looking at the baseline and before scoring the proposed method. Q07-Q09 are persistent and mainly test clip selection. Boundary frames can be ambiguous. Labels are used only to evaluate retrieval.
