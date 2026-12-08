# Direct allocator comparison

Freeze the following before screening. Use the train split of Hendrycks MATH algebra levels 4 and 5, with Qwen2.5-Math-1.5B-Instruct at the requalification revision. Sort unique whitespace-normalized problems by SHA-256. Reserve the first 16 for screening (four independent draws each), the next 64 for development evaluation, and shuffle the remainder per training seed. Never load test. Use the last submitted box, preserve its LaTeX and verify symbolic equivalence. Audit the first four positive and four negative screen responses in question/draw order against the worked solutions. Screen at 2048 tokens and reconsider if missing submissions or truncation exceed 10%, or rewards are near-uniform. Fallback is ordinary Qwen2.5-1.5B-Instruct on GSM8K.

Keep the historical shrunken median cost, empirical variance, randomized tie breaks and Algorithm 1 schedule. Use logical batches of 16, seed 961 then 962 and 963 if feasible, rank 16, AdamW at 5e-5, two passes of eight prompts per minibatch. Draw in pairs with an absolute block offset. Use fp32. Run the first fixed collection as readiness and continue all arms on a successful mechanical check.

Freeze the numerical horizon after screen timing and before training. Use common initial, intermediate and terminal evaluations, with one greedy and two sampled draws per question. Compare the last evaluated complete policy at or below each registered budget, report slack, and separately report equal-collection endpoints. No extrapolation. Bootstrap paired question means within seed. Report training seeds individually. Log token and time costs including failed attempts.

## Fallback freeze before GSM8K screening

The MATH algebra screen returned 50/64 automated positives, zero mixed two-probe groups, and two mixed four-probe groups. All first four audited negatives were correct answers to a multipart problem whose solution boxed each point separately. The first four positives agreed. Retain this as a failed screening configuration. The implemented MATH grader has not been validated for multipart references.

Use general Qwen2.5-1.5B-Instruct revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 on GSM8K training questions with at least four reference calculator annotations. Exclude the historical qualification training and evaluation panels and the validation_split exclusions. Apply the same hash ordering, screen/evaluation sizes and settings as above. Use the numeric reference after ####, removing numeric thousands separators from this reference only. Retain the common symbolic boxed prediction grader.

## Selected configuration and budget freeze

The fallback had 23/64 unparseable answers under box-only grading. Many submitted their answer in plain English. Before training, allow an unboxed final statement with one numeric candidate after the final equality or answer marker, using the existing exact numeric parser. On the frozen bank this gave 35/64 correct, two missing, zero truncated, seven mixed two-probe groups and 10 mixed four-draw groups (counts are recomputable from the bank). The first four positives and four negatives under the revised rule agreed with review. This is development calibration. Retain the original scores and answer text.

Seed 961 first, then 962 and 963 in complete four-arm blocks as feasible. Report 50,000 and 95,000 generated training tokens using the last evaluated complete collection at or below each coordinate. Evaluate collections 1 and 2 and the first collection reaching 95,000, including that last collection as a rollout-matched or actual-coordinate endpoint when applicable. If collection 3 remains below the terminal budget, evaluate it as well. Account for every token of the bracketing collection. Compare at equal collections for all supported points. Use full-precision T4 execution with zero-dropout activation recomputation during optimization; keep the pre-update parity check. No additional fixed-eight qualification.

## Instructor-project scope amendment during seed 961

At the user's request, omit random progressive from every seed to save time. Fixed-8, VIGOR and CA-VIGOR are the three primary arms. Keep budgets, evaluation, optimizer and data fixed. The variance-selection contrast against a random depth-matched control will remain unavailable. The scope change was made during fixed-eight training, before any VIGOR or CA-VIGOR run.

## Reproducing the completed three-arm study

On a CUDA device, use PyTorch with Transformers 4.57.6, PEFT 0.17.1, Math-Verify 0.6.1 with ANTLR 4.13.2, pandas and PyArrow. From the repository root, the following command runs the fixed-eight trajectory for seed 961. Set the output directory and arm separately for each run. Use seeds 961, 962 and 963. Include --eval-initial on fixed8 only. VIGOR and CA-VIGOR reuse their paired seed's initial evaluation.

```bash
python -m research.comparison.train out/fixed8-961 \
  --arm fixed8 --seed 961 --budget 95000 --eval-steps 1 2 3 --eval-initial \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --model-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --dataset openai/grade-school-math \
  --dataset-revision 3101c7d5072418e28b9008a6636bde82a006892c
```

The registered analysis reads the locally preserved Colab archives from artifacts/comparison/<arm>-<seed>/<attempt>/evidence.zip. Run `python -m research.comparison.analyze artifacts/comparison research/comparison/results.json` there, then `python -m research.comparison.figures research/comparison` with matplotlib installed. The committed results.json contains the question scores, per-round decisions, costs, optimizer diagnostics, archive hashes and paired intervals. The figures can be regenerated directly from it.

No training response reached the 2,048-token cap. The selected grader marked 103 of 3,456 training responses unparseable. The independent experimental unit for training variability is the paired seed. All seeds used the same 64 evaluation questions.
