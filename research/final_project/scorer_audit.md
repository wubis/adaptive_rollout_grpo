# What changed when actual reasoning was scored?

Two initial VIGOR engineering runs stopped during generation. Seed 811 completed six training responses and four greedy validation responses. The outstanding two-response dispatch had an upper bound of 512 additional tokens. Seed 813 completed fourteen training responses and four validation responses, also leaving a 512-token reservation. Those reservations remain charged conservatively when bounding spend. Each run performed zero optimizer steps. Their archives and scorer versions permit offline review.

| Sample | Mathematical reading | Observed defect |
|---|---|---|
| Seed 811, crayons | From 16 times the requested number equalling 128, the response concludes eight crayons. | A correct unboxed terminal equality was graded zero. |
| Seed 811, buildings | The response adds 1,000, 1,000, 150 and 25 to obtain 2,175. | An inline mathematical equality followed by a unit phrase was missed. |
| Seed 813, quarters | A replacement costing 35 dollars consumes 140 of 160 quarters, leaving 20. | The response continued into another coin problem without a heading. |
| Seed 813, books | 60 books times 320 pages times 75% divided by 80 days gives 180 pages/day. | The response restated the scalar answer in prose before starting another question. |

All four observations came from development outputs. Final scorer v3 adds boundaries for model-generated questions, a terminal-equality fallback and a restricted conclusion fallback, in addition to marked exact numerical answers. Rerunning it on the two archives changes three seed-811 labels and two seed-813 labels from zero to one. These are regression cases selected during development. Agreement on them cannot estimate future error.

Qualification uses previously unseen prompts at seed 815. For the first 16 probe responses, an AI-assisted mathematical reading agreed with all 16 scorer decisions. Nine were incorrect or incomplete and seven were correct. The probe decisions in generation order were 0,1,0,0,1,0,0,0,0,1,1,1,1,1,0,0. One answer reversed the direction of the requested height difference, then offered the correct number for a counterfactual question; the original-question label was zero. Another boxed the correct class size before switching to combinatorics; the original answer was retained. This is a small, non-independent diagnostic sample.

In deeper seed-815 groups, the v3 parser missed boxed units and a follow-up phrased as an instruction. A candidate v4 accepted units from the question and recovered four errors among the first 40 training responses. Previously uninspected outputs still contained an unheaded task or follow-up verification code after a correct calculation. This motivated replacing extraction for the primary study with an explicit generated answer field. The expected answer is withheld from this readout. The deterministic scoring operation compares the submitted signed integer to the gold integer exactly. The old prose, original hashes and labels remain available for sensitivity analysis.
