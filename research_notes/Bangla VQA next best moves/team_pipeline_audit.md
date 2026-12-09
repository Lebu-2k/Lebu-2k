# Onneshon team pipeline audit: techniques used vs not used, measured numbers, improvement-plan PDF, risks, time budgets

All sources are local files. Upload folder abbreviated below as `UP` = `/root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/`; repo = `/home/user/Lebu-2k/`. Links use `file://` URLs. No web search was needed.

## Which uploaded copies are authoritative (duplicate check), and do they contain measured results?

### Takeaway
Every duplicate set is byte-identical (same MD5), so it does not matter which copy is used. I used the newest uploads named in the brief. **None of the four assigned teammate notebooks contain any saved outputs**: every code cell has `execution_count = None` and 0 outputs. Their only numbers are in code comments. The measured logs come from other team files in the same folder (listed below) and from the user's own eval report.

### Cited Findings
- Improvement plan PDF: `1153c58c-`, `e9a89b71-` and an older `60becf1c-` (Dec 6) all have MD5 e3685f22…; the PDF is 17 pages — [plan PDF](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/1153c58c-Bangla_Cultural_VQA_Improvement_Plan.pdf)
- `onneshon_nb2_qwen35_9b_rag_ft`: `d27b5743-`, `371e3114-` and `7a1f48ca-` are identical (MD5 4420098c…). The notebook is a single code cell (a `# %%` script), with 0 outputs — [nb2](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/d27b5743-onneshon_nb2_qwen35_9b_rag_ft_1.ipynb)
- `neon-cooking`: `9819beb5-`, `7b6fe7cb-` and `36bff0a6-` are identical (MD5 3e0787e4…): 7 cells, 0 outputs — [neon-cooking](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/9819beb5-neon-cooking_1.ipynb)
- `allah-malum`: `baab07f0-`, `04bec054-`, `07af2f20-` and `c1508361-` are identical (MD5 6900bf06…): 6 cells, 0 outputs — [allah-malum](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/baab07f0-allah-malum.ipynb)
- `onneshon_31b_heldout`: `dd4af1be-`, `27fd23bf-` and `1447cbdb-` are identical (MD5 d1968d2a…): 9 cells, 0 outputs — [31b_heldout](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/dd4af1be-onneshon_31b_heldout.ipynb)
- Other files in the same folder that DO have executed logs (used below as supplementary evidence):
  - `62d36c9e-Qwen3.5-9b_3_epoch_fine_tune_Gemma_26B.ipynb` (11 outputs; the run labelled `qwen3.5-9b-ft-e3`)
  - `632b89e2-V1.ipynb` (25 outputs; the first Gemma-4 31B check on 100 rows)
  - `7a84167c-gemma-4-26b-a4b.ipynb` (27 outputs; the 0.800911 baseline)
  - `371e264d-eval_report.json` and `e832e3c5-eval_table.csv`, written by the user's own `test2h_cascade_qwen.py` (300 eval questions; that script says it writes `eval_report.json`/`eval_table.csv`) — [test2h_cascade_qwen.py](file:///home/user/Lebu-2k/test2h_cascade_qwen.py)

### Inferences
- The teammate notebooks were exported before running, or with outputs cleared. So the held-out results these designs print (for example "Dual-LoRA 50/50 Ensemble held-out CV" in nb2 and the stacker CV in neon-cooking) are **not recorded anywhere in the files**.

### Gaps
- No executed version of nb2, neon-cooking, allah-malum or 31b_heldout was provided, so their actual held-out accuracies and timings cannot be confirmed from files.

## What does each team notebook do (model, prompt, images, TTA, retrieval, fine-tuning, ensembling, routing, verifier, measured numbers)?

### Takeaway
The team's best system (0.8668 LB) has these parts:
- **Gemma-4 31B (bnb 4-bit), zero-shot, letter-logit scoring** with a Bangla system prompt.
- A **cascade**: one whole-image pass at 560 soft tokens. The hardest 30% (smallest gap between the top-2 raw letter logits) are re-scored with **the whole image plus 4 fixed quadrant tiles** (280 tokens each) × **5 cyclic option orders**, sharing a KV cache.
- A TF-IDF text-model tie-breaker at weight 0.05.
- **Stacking** with a 3-epoch distilled Qwen3.5-9B LoRA: a calibrated conditional-logit stacker with per-model temperatures, weights and 4 letter-bias terms, fit by 5-fold CV on the 596 held-out questions.

No notebook uses a judge, verifier, reranker, chain-of-thought or self-consistency. All of them force `enable_thinking=False`.

### Cited Findings
**allah-malum (the 31B test pipeline that scored 0.852)** — [allah-malum](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/baab07f0-allah-malum.ipynb)
- Model: `unsloth/gemma-4-31B-it-unsloth-bnb-4bit`, fp16, `device_map="auto"` with `max_memory={0: "10GiB", 1: "13.5GiB"}`, so one model is split across both T4s (model-parallel, not data-parallel).
- Three "T4 patches":
  - Linear4bit layers that have no quant_state are restored to fp16 `nn.Linear`.
  - The compute dtype of real 4-bit layers is set to fp16.
  - bf16 parameters are cast to fp16, staged through CPU.
- Prompt: a Bangla system prompt ("expert in Bangladesh culture, news photos, daily life, history…; read any Bangla/English text or signboard; output only the letter"). User message: `প্রশ্ন:` + options `A) …` + "write only the letter". The chat template uses `enable_thinking=False`, and `close_thought_tail` appends an empty thought channel.
- Scoring: logits of the 5 letter tokens at the last position (`logits_to_keep=1`). Images are EXIF-transposed, RGBA is composited on white, and `max_side=2048`.
- Stage 1: text-only model. Char 2–5 + word 1–2 TF-IDF on `question [SEP] option`, plus 16 numeric option features (lengths, ranks, peer similarity), with LogisticRegression C=0.8 and GroupKFold(5). It produces OOF train logits and test logits averaged over the 5 fold models. The printed accuracy was not saved.
- Stage 2: whole image at 560 soft tokens, one option order (identity); falls back to 280 tokens on OOM/NaN. Config comment: "~4.43 s/row".
- Stage 3 routing: `esc_fraction=0.30`, the hardest 1,184 test rows by "exact float32 logit margin" (top-1 minus top-2 raw letter logits).
  - These rows get `make_whole_plus_4tiles` (whole image + TL/TR/BL/BR crops with 10% centre overlap, 280 soft tokens each = 1,400). The prompt says the first image is the full scene and the next 4 are zoomed corners.
  - Cyclic option shifts `(0, 2, 4, 1, 3)`. The prefix (system + 5 images + question) is prefilled once and each shift's suffix is scored from a deep-copied KV cache.
  - The tiled result **replaces** the base logits on escalated rows.
  - Code comments: "First 3 = validated 3x TTA (0.9300 CV)" and "validated +7.0% jump: 0.8600 -> 0.9300".
- Final blend: `(1-0.05)·log P_tta5 + 0.05·log P_text`.
- Measured on the leaderboard (code comment in the last cell): "submission_logit_avg.csv which gives 0.852077, previous submission.csv 0.849544".
  - The 0.852 file is **logit-averaged** 5-order tiles plus `0.05 × raw text logits`.
  - The 0.8495 file is probability-averaged.
- Wall-clock guard `max_run_hours=11.0`; checkpoint every 250 rows (base) and every 50 rows (tiles).

**onneshon_31b_heldout (the 31B on the 596 held-out questions + stacking; source of the 0.854 / 0.8668 combination)** — [31b_heldout](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/dd4af1be-onneshon_31b_heldout.ipynb)
- Runs the allah-malum pipeline "exactly as in his 0.852 notebook" on the 596 held-out ids. The ids are read from the `qwen3.5-9b-ft-e3__train__*.npz` file. Test outputs (`gemma4_31b_test_tiled_tta5_logits.npy`, `stage1_text_test_logits.npy`) are reused, not recomputed.
- Final held-out score = `Lt + 0.05·oof_text`. It prints base acc, tiled acc and tie-break acc, plus base→tiled on the escalated rows.
- Writes `vqa_analyze.py`, which provides:
  - Wilson CI, ECE, accuracy per regex question category (ocr_text, counting, color, action, spatial, location, person_id, species_obj, festival_rel, year_date, why_meaning, politics_org), predicted-letter share vs gold.
  - Cross-validated letter-bias correction (`letter_bias_cv`).
  - A linear probe on hidden states (`probe_cv`, only if hidden states were saved).
  - Pairwise tables: agreement, oracle, McNemar, CV blend weight, and a confidence cascade (the second model runs on the primary's least-confident 0–100%).
  - `fit_stack`: temperature-scale each model, then score = Σ a_k·calibrated log p_k + 4 letter biases (L-BFGS); CV with StratifiedKFold(5, random_state=0).
- Combinations tested: 31B; 31B+Qwen-ft-e3; 31B+26B; 31B+Qwen+26B. It writes a submission only if a combination beats 31B alone by ≥1.0 point on the held-out set, and only if a train-vs-test agreement check is within 10 points.
- Measured numbers: none in this file (no outputs).

**neon-cooking (Qwen3.5-9B QLoRA with the 'bnsys' prompt + stacker)** — [neon-cooking](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/9819beb5-neon-cooking_1.ipynb)
- Model: `Qwen/Qwen3.5-9B`, NF4 with double quantisation, fp16 compute, `llm_int8_skip_modules=["visual","vision_tower","vision_model","multi_modal_projector","lm_head"]`, sdpa attention.
- Prompt: the same Bangla system prompt as the 31B ("bnsys"). Thinking is disabled: `enable_thinking=False`, or `<think>\n\n</think>\n\n` is appended.
- Images: `max_pixels=401_408` (≈633×633).
- LoRA: r16, α32, dropout 0.05, on all LM linear layers (excluding visual/vision/lm_head/mtp/merger/projector names).
- Loss: cross-entropy over the 5 letter logits (logsumexp over the "A" and " A" token variants), with label smoothing 0.05. Options are shuffled with a random permutation per example.
- Optimiser: AdamW lr 1.2e-4, wd 0.01, warmup 20, cosine down to 0.1×; accum 8; 2 epochs.
- GPU 0 trains on the 2,380 non-held-out rows and evaluates the 596 held-out rows after each epoch in identity and reversed order ("rev2"). GPU 1 trains on all 2,976 rows at the same time.
- Best epoch: chosen by held-out rev2 accuracy.
- Test scoring: DP=2 shards in identity order, plus a reversed-order pass only if elapsed time < 5.7 h.
- Stacker (cell 6):
  - Combos: 31B_Tiled + Friend_Qwen_bn (commented "Friend's 0.866767 LB baseline"), 31B + Your_Qwen_bnsys, and the 3-way.
  - Letter-bias modes: none, l2 (λ 0.05) and unregularised.
  - The best of these 9 is picked by 5-fold CV on the same 596 rows.
  - The header says "Beat 0.8523 to Beat 0.866767 LB".
- Measured numbers: none in file. Comments give estimates: "~3.1 s/ex", "~5.1h parallel training", "Pass 1: Identity option order (~32 min)", and "Compare vs Friend's 0.7315 Qwen".

**onneshon_nb2_qwen35_9b_rag_ft (Qwen3.5-9B LoRA + look-alike and Wikipedia hints, 2 seeds, TTA3)** — [nb2](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/d27b5743-onneshon_nb2_qwen35_9b_rag_ft_1.ipynb)
- Model and adapter: Unsloth `FastVisionModel` on `unsloth/Qwen3.5-9B`, 4-bit. LoRA r16, α32, dropout 0.05 on language attention+MLP; the vision layers are frozen.
- Recipe: TRL `SFTTrainer` with `UnslothVisionDataCollator`, bs 2 × accum 8, lr 2e-4, cosine, warmup 15, `adamw_8bit`, 1 epoch, max_seq 1024.
- Images: `MAX_SIDE = 448` for both training and inference.
- Training data:
  - Non-held-out competition rows ×2 (identity order + one shuffled copy) = 4,760 rows, with **30% "RAG dropout"** (hints removed).
  - Plus 1,600 unique-image external VQA items per seed from `clean_external_vqa.jsonl` (NB1 output; the source datasets are not named). External items get no hints.
  - 398 optimiser steps ("~2.0 hrs").
- Hints come precomputed from NB1's `rag_hints_train.parquet` and `rag_hints_test.parquet`:
  - `img_rag_hint` is truncated to 220 characters and labelled "সদৃশ ছবির তথ্য" (similar-image info).
  - `wiki_rag_hint` is truncated to 260 characters and labelled "প্রাসঙ্গিক তথ্যসূত্র" (relevant reference).
  - The system prompt says to use the supplied info if relevant but to prioritise visual evidence.
- Two seeds (42 and 108) are trained in parallel, one per T4.
- Inference: DP=2, **TTA3** with cyclic shifts (0, 2, 4), softmax over the 5 letters, then probabilities averaged. Covers the 596 held-out + 3,947 test rows ("~35 min per adapter").
- Prints held-out CV for s42, s108 and the 50/50 ensemble "vs. old ft-e3: 0.7315". **No outputs in the file.**

**Supplementary executed team logs**
- `qwen3.5-9b-ft-e3` (the "Friend_Qwen_bn" stacked into the 0.8668 submission) — [62d36c9e](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/62d36c9e-Qwen3.5-9b_3_epoch_fine_tune_Gemma_26B.ipynb)
  - Setup: 3 epochs, distillation from Gemma-4 26B train predictions ("2976 soft targets, T=4.43, … kd_alpha=0.3"). LoRA on "248 linear layers in the language model" (including Gated-DeltaNet `in_proj_qkv/z/a/b`), 43.28M trainable parameters.
  - Held-out accuracy by epoch: 0.7013 / 0.7215 / 0.7315.
  - Single models on the 596 held-out rows: 26B 0.7768; Qwen zero-shot 0.6275; Qwen FT 1 epoch 0.6963; Qwen FT 3 epochs 0.7315.
  - Stacker CV: 26B alone 0.7718; 26B+Qwen zero-shot 0.7701; **26B+Qwen FT-3ep 0.8104**; 3-way 0.8054.
  - Fitted stacker: "temperatures [4.41, 1.17] | weights [0.733, 0.64] | letter bias [0.0, -0.349, -0.247, 0.122, -0.456]". Test predictions changed vs 26B alone: 9.83%.
- 31B first check — [V1](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/632b89e2-V1.ipynb)
  - "Gemma 4 31B Accuracy: 0.8600 (26B A4B was 0.8300 | Qwen3.8 was 0.7400)" on 100 rows; Macro F1 0.8532.
  - Speed: "4.50s/img -> Projected 3,947 test runtime: 4.93 hrs".
  - Load log: "Restored 190 unquantized layers to nn.Linear (e.g. ['model.vision_tower.patch_embedder.input_proj', …])" and "410 real 4-bit layers". So the 31B vision tower runs in fp16.
  - Step-0 top token 'D' at 0.9984.
- 26B-A4B baseline (LB 0.800911 per the PDF) — [26B](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/7a84167c-gemma-4-26b-a4b.ipynb)
  - AutoRound `tritonv2_zp` falls back to `linear_loop`: "Finished 3947 rows in 4.94 hrs".
  - Predicted letters A776 / B945 / C799 / D711 / E716.
  - Step-0 top-5: B 0.4472, 'এই' 0.2842, C 0.1242.

### Inferences
- The 0.8668 LB system = allah-malum 31B outputs (logit average + 0.05 text) stacked with the `qwen3.5-9b-ft-e3` LoRA. Evidence: neon-cooking's comment "('31B_Tiled', 'Friend_Qwen_bn') # Friend's 0.866767 LB baseline" and the 31b_heldout design.
- The held-out figure printed for it is 0.8523 in neon-cooking's header. The brief says ≈0.854. The small difference probably comes from different stacker settings or CV seeds; I could not confirm it from the files.
- The "0.8600 → 0.9300" comments in allah-malum match the 100-row V1 split (V1 measured 0.8600). So the +7-point claim is most likely on ~100 questions (95% CI ≈ ±6–7 points), not on the 596 held-out set.
- neon-cooking and nb2 are attempts to replace or add a second Qwen member. Neither has recorded results, so their value is unknown.

### Gaps
- The actual held-out accuracy of the 31B pipeline alone (base, tiled, +text) on the 596 rows is not in any file.
- The stacker temperatures, weights and letter bias behind 0.8668 are not in any file.
- nb2 and neon-cooking held-out and LB results are not in any file.
- NB1 (which builds `rag_hints_*.parquet` and `clean_external_vqa.jsonl`) was not provided. Not known: what the look-alike/Wikipedia retrievers are, which external datasets are used, or how leakage was checked.

## Which techniques are USED vs NOT USED anywhere in the team's work (and in the user's own work)?

### Takeaway
**Used by the team:**
- fixed whole + 2×2 quadrant tiling on low-margin rows
- cyclic option-order TTA (5 orders on tiles; 3 in nb2; identity + reverse in neon-cooking)
- letter-logit scoring
- a calibrated conditional-logit stacker with letter-bias terms, CV'd on 596 rows
- LoRA SFT / letter-CE fine-tuning of Qwen3.5-9B, including KD from Gemma-26B
- a TF-IDF text-prior tie-breaker
- ungated look-alike + Wikipedia text hints with 30% hint dropout (nb2, results unknown)
- external VQA data (source unnamed)

**Not used anywhere in the team's files:**
- attention-guided cropping (ViCrop)
- image-first entity retrieval + section reranking (EchoSight)
- any cross-encoder/bge-reranker
- explicit relevance gating (ReflectiVA)
- PriDe-style label-free prior estimation
- model soups / weight averaging
- RL fine-tuning (GRPO / Visual-RFT)
- VCD / contrastive decoding
- named datasets BangladeshiVQA / Bayanno / ChitroJera / CVQA
- any judge / verifier / LLM reranker
- chain-of-thought or self-consistency (thinking is explicitly disabled)

### Cited Findings
Presence matrix. Evidence comes from the code read above plus keyword sweeps over all team notebooks and the user's repo scripts.

| Technique | Team status | Evidence / where | User's own work |
|---|---|---|---|
| Fixed tiling / zoom | USED: whole + TL/TR/BL/BR (10% overlap), 280 tokens/tile, on the hardest 30% by top-2 logit margin, 5 cyclic orders, replaces base | [allah-malum](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/baab07f0-allah-malum.ipynb) `make_whole_plus_4tiles`, `esc_fraction 0.30` | test2h: tiles boxes (0–.55, .45–1); eval below |
| Attention-guided cropping (ViCrop) | NOT USED: no attention maps or saliency anywhere | keyword sweep: no hits | not used |
| Image-first retrieval + reranking (EchoSight) | PARTIAL: an image look-alike hint (`img_rag_hint`, built in NB1) is used as text, but no image→entity→article/section pipeline and no reranker | [nb2](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/d27b5743-onneshon_nb2_qwen35_9b_rag_ft_1.ipynb) | SigLIP 2 look-alike neighbours + learned option scorer + Bangla hints ([image_lookalike_jepa.py](file:///home/user/Lebu-2k/image_lookalike_jepa.py)); no reranker |
| Cross-encoder reranking (bge-reranker) | NOT USED | no "rerank" hit in any team file | not in qwen9b_rag_3080.py either (no "rerank" hit) |
| Retrieval relevance gating (ReflectiVA) / hint dropout | Hint dropout USED in nb2 training (30% of competition rows lose both hints). No learned or confidence gate at inference: all held-out/test rows get hints. A prompt instruction says "use if relevant, prioritise image" | nb2 lines "2x upsampled … with 30% RAG dropout", `use_hint = rng.random() > 0.30` | look-alike hints only if image cosine ≥ `hint_min` 0.6, top `hint_k` 3 (a similarity threshold, not a relevance model) |
| Letter-prior debiasing | Stacker letter-bias terms USED (4 free biases; neon-cooking also tests L2 and unregularised); `letter_bias_cv` in vqa_analyze; cyclic TTA. **PriDe proper (estimate the prior on unlabeled test with permutations, then subtract) NOT USED** | [31b_heldout](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/dd4af1be-onneshon_31b_heldout.ipynb) `fit_stack`; [62d36c9e](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/62d36c9e-Qwen3.5-9b_3_epoch_fine_tune_Gemma_26B.ipynb) fitted bias [0, -0.349, -0.247, 0.122, -0.456] | DoRA: options shuffled every time |
| Model soups / weight averaging | NOT USED. nb2 ensembles 2 seeds at the probability level only | nb2 `cv_ens = 0.5*p_s42 + 0.5*p_s108` | not used |
| RL fine-tuning (GRPO / Visual-RFT) | NOT USED (word-bounded search for GRPO/DPO/PPO: no hits) | — | not used |
| Contrastive decoding (VCD) | NOT USED by the team | — | user's [validation_experiments.py](file:///home/user/Lebu-2k/validation_experiments.py) §15: "Contrastive / PMI scoring (subtract no-image log-prob) … Implemented (Section 6c)"; results not in files read |
| Knowledge distillation | USED: Gemma-26B soft targets, T 4.43, α 0.3 | 62d36c9e log | DoRA run: same KD (α 0.3, T 4.43) |
| Extra datasets | nb2: 1,600 external items/seed from `clean_external_vqa.jsonl` (source not named). BangladeshiVQA, BanglaVerse, Bayanno, ChitroJera, CVQA are **not named in any team notebook** | keyword sweep | qwen9b_dora_3080.py docstring: "--extra_jsonl, e.g. BanglaVerse converted to 5 options"; 14,347-question extra pool (brief) |
| Model-as-judge / verifier / LLM reranker of candidates | NOT USED. The only "second opinion" is the score-level stacker and cascade (no generative verification) | keyword sweep: "judge" only in a speed-log string | not used |
| Self-consistency / chain-of-thought | NOT USED: every notebook sets `enable_thinking=False` and closes the thought channel | allah-malum `close_thought_tail`; neon-cooking `build_prompt_text`; nb2 `build_qwen_prompt` | validation_experiments §15: thinking-mode diagnostic "Implemented as a small diagnostic"; "Self-consistency … Not implemented: too slow" |
| Cascades / routing | USED: base → tiles on the lowest-margin 30%; vqa_analyze also simulates "second model on least-confident x%" | allah-malum, vqa_analyze `pair_report` | test2h measured cascades 10–100% |
| Text-only prior | USED: TF-IDF LR tie-breaker, w = 0.05 on raw logits | allah-malum Stage 1 | — |
| OCR sidecar | NOT USED by the team (the 31B prompt only asks the model to read signs) | — | validation_experiments: tesseract `ben` optional |

Measured evidence on these techniques (user's own 300-question eval: V100 = 100 tuned-on rows + FRESH = 200 untouched rows) — [eval_table.csv](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/e832e3c5-eval_table.csv), [eval_report.json](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/371e264d-eval_report.json):
- 31B baseline at 560 tokens: 0.843. With 280 tokens: 0.813 (8 wins / 17 losses).
- Cascade 560 → tiles: 0.867 on 10%; 0.883 on 20% (13 wins / 1 loss, p = 0.002); 0.880 on 30%; 0.883 on 50% and on 100%.
- Cascade 280 → tiles: 0.84 on 10%; 0.867 on 20%.
- Qwen3.5-9B alone: 0.68.
- Ensembles (weight picked on other folds):
  - "cascade50 + 0.2×Qwen": 0.887 (5-fold CV 0.883)
  - "560 + 0.4×Qwen": 0.847 (CV 0.843)
- Image retrieval as an ensemble member: weight 0.0 in every fold and every pairing (e.g. "560+retrieval" CV 0.843 = baseline), i.e. **no gain**.

Caller-provided record of the **user's own work** (not team work; not re-verified except where marked):
- `qwen9b_dora_3080.py` — [file](file:///home/user/Lebu-2k/qwen9b_dora_3080.py)
  - Setup: Qwen3.5-9B 4-bit; DoRA r16 on all LM linear layers; letter-logit scoring; options shuffled every time; label smoothing 0.05; KD from Gemma-4 26B (α 0.3, T 4.43); AdamW + cosine; 3 epochs of 2,380 competition + 2,400 extra questions each.
  - Held-out 0.7315 (identity order) / 0.7299 (two option orders); the teammate's LoRA was also 0.7315. Test scoring not done yet.
  - Verified in the repo: commit 93b181c adds `".*visual"` etc. to `llm_int8_skip_modules` and a warning if any vision layer is Linear4bit (lines 429–453).
- `image_lookalike_jepa.py` — [file](file:///home/user/Lebu-2k/image_lookalike_jepa.py)
  - SigLIP 2 + bge-m3 embeddings; strict leak check (762 of 14,347 extra questions dropped, 381 matching test; the Qwen run trained on 57 test-like ones); look-alike scorer + Bangla hints; VL-JEPA-style predictor (~45M parameters, 3 seeds); SigLIP zero-shot option scoring.
  - Outputs `.npz` files for held-out + test. Not yet stacked; held-out accuracies not recorded.
  - Verified in code: for the held-out scope the neighbour pool is `train fold != 0 + extra`, and same or near-identical photos (`S >= dup_thr`) are excluded.
- `qwen9b_rag_3080.py` — [file](file:///home/user/Lebu-2k/qwen9b_rag_3080.py): Wikipedia RAG (bge-m3, 6 searches incl. one per option) + optional look-alike hints; written, not run.

### Inferences
- Tiling is the one image technique with measured value. On eval300 the 560→tiles cascade saturates by about 20% escalation (0.883 at 20/50/100%), so the team's 30% routing sits at the plateau.
- No team file measures whether better routing (e.g. by question category such as ocr_text/spatial), attention-guided crops, or more tile resolution would add more.
- Image look-alike retrieval used as a score showed zero stacking weight on eval300. Look-alike hints used as prompt text (nb2, user's RAG script) are untested on held-out.

### Gaps
- Which external datasets `clean_external_vqa.jsonl` (nb2) contains, and whether it was leak-checked against test/held-out the way the user's 762-question check was.
- Whether the user's validation_experiments.py techniques (PMI/no-image contrast, option-text likelihood, retrieval few-shot, thinking diagnostic) were ever run, and with what results. No result file for them was among the files read.
- Whether the Qwen3.5-9B in eval300 ("Qwen3.5-9B alone 0.68") was zero-shot or fine-tuned is not stated in eval_report.json.

## What does the improvement-plan PDF recommend, in what order, with what expected gains and costs? Does it mention a judge or verifier?

### Takeaway
The PDF was written against the **Gemma-4-26B-A4B 0.800911 baseline** (it predates the 31B pipeline). Its priorities, in order:
1. 5-fold stratified CV.
2. PIL RGBA fix + a serving-engine benchmark (vLLM W4A16 / llama.cpp).
3. A 3-architecture ensemble with PriDe + selective 5-shift TTA, a PaddleOCR-VL Bangla OCR sidecar, confidence-gated BGE-M3 RAG, multi-dataset QLoRA (incl. a decision-head variant), and confidence-gated `enable_thinking=True` on the bottom 15–25%, all fused by a 5-fold OOF meta-stacker.
4. For Stage 2, a 4-tier time-budgeted cascade (≤4.11 s/sample).

It gives **no quantified accuracy gain per lever**, only runtime budgets. It **does not propose a judge, verifier or LLM reranker**. Its final decision layer is a CPU meta-stacker.

### Cited Findings
All from [plan PDF](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/1153c58c-Bangla_Cultural_VQA_Improvement_Plan.pdf) (text extracted with pdftotext; 17 pages).

**Diagnosis of the 26B baseline**
- 4.506 s/sample ("3,947 rows in 4.94 hrs") projects to 12.52 h for 10,000 rows.
- Option-B bias: 23.94% of test predictions vs a 20.77% training prior (χ² 38.01, p = 1.11e-07).
- ≥33.32% step-0 probability leaks into Bangla words.
- `enable_thinking=False`.
- VAL_SAMPLES = 100 (±7.84 pp CI).
- `max_soft_tokens = 560` vs 1,120 supported.
- PIL palette-transparency warning.
- TF-IDF option-only CV 0.3683 vs letter prior 0.2157 vs question+option 0.3454.

**Taxonomy (multi-label)**
- ocr_text 22.58%; spatial 22.82%; action 8.77%; color 3.93%; counting 0.77%.
- location 5.34%; festival_rel 5.11%; person_id 5.04%; why_meaning 4.74%; politics_org 3.60%; year_date 2.45%.
- species_obj 14.35%; untagged 27.52%.

**Decision heads**
- Rejects JEPA / pure-embedding heads as the primary solver ("Reject as solver; use SigLIP 2 / Qwen3-VL-Emb for RAG") because of the 256×256 input and weak Bangla grounding.
- Recommends an option-scoring head (Clef / Unsloth FastDecisionModel) only as a "fast calibrated specialist and ensemble anchor". Cost: Gemma-4-E4B trains "in 49 minutes" at 14.4 GB VRAM. It notes no independent VQA evidence for such heads.
- Meta-stacker rated "Mandatory final decision layer", "Trains in <10s on CPU".

**Five levers, in the PDF's order**
1. **PriDe + selective cyclic TTA**: "removes letter-ID selection bias at ~1.2× total compute". Calibrate on 5% of test with all 5 shifts, subtract the estimated log-prior (damped, tuned by CV) from 1× predictions, and run full 5-shift TTA only on the bottom 5–10% (p_top1 − p_top2 < 0.15).
2. **OCR sidecar**: PaddleOCR-VL-1.6-Bangla (0.9B; GGUF / 24 MB LoRA). Validate it on the ~672 ocr_text items first, because it was trained on printed text. Inject its output "strictly as noisy auxiliary hints".
3. **Confidence-gated offline RAG**: BGE-M3 (or Qwen3-Embedding-0.6B) + FAISS over Bangla/English Wikipedia + Banglapedia; ~30–45 ms/query. Optional visual k-NN with SigLIP 2 / Qwen3-VL-Embedding. "gate RAG strictly to entity/knowledge queries or low-margin items: injecting encyclopedic text into pure spatial, color, or counting queries adds distraction noise."
4. **Multi-dataset QLoRA**:
   - BangladeshiVQA (2,068 images, ~7k QA, CC BY-NC 4.0, verify the rules)
   - BanglaVerse (1,152 images, 20,727 QA, verify the licence)
   - Bangla-Bayanno (52,650 QA, CC BY 4.0, sample 5–8k)
   - BengaliVQA (CC BY 4.0)

   Convert to 5-choice questions with BGE-M3 hard-distractor mining and shuffle options every epoch. Fine-tune Qwen3-VL-8B and Gemma-4-E4B (SFT vs FastDecisionModel). Use 5-fold OOF models.
5. **Confidence-gated thinking + meta-stacking**:
   - LR / MLP / GBDT stacker over PriDe-debiased log-probs from different families, margins, entropy, agreement flags, OCR-option similarity, and option-only priors.
   - `enable_thinking=True` with Qwen3.8-27B or Gemma-4-26B-A4B on the bottom 15–25% (plus OCR/cultural flags), conditioned on OCR text + top-k BGE-M3 passages.

**Stage 1 steps**
- (1) 5-fold stratified CV and report Acc, Macro-F1, ECE, χ² and McNemar.
- (2) RGBA fix; upload weights + the FAISS dataset; benchmark vLLM (W4A16 Marlin + Triton tile clamp) and llama.cpp Q4_K_M on 200 CV items; check step-0 top-5 tokens.
- (3) Full-test ensemble of Gemma-4-26B-A4B @1120 + Qwen3.6-35B-A3B + Qwen3.8-27B and/or QLoRA Qwen3-VL-8B, with PriDe + selective TTA + OCR/RAG/CoT on flagged items, fused by the meta-stacker.

**Stage 2 cascade** ("figures represent maximum allowable per-tier runtime targets … not measured benchmarks")

| Tier | What | Coverage | Budget |
|---|---|---|---|
| 1 | Qwen3.6-35B-A3B (TP=2 vLLM) or QLoRA Qwen3-VL-8B (DP=2) + PriDe | 100% | ≤1.60 s/sample |
| 2 | Gemma-4-26B-A4B QAT at 1120 tokens | 50–100% | ≤1.50 s |
| 3 | OCR + RAG + Qwen3.8-27B thinking | bottom 15–20% | ≤1.00 s amortised (≤5.00 s raw) |
| 4 | CPU stacker | 100% | <0.01 s |

- Total ≤4.11 s/sample (≤11.42 h); safe ceiling 4.140 s/sample (11.50 h).
- A self-throttling controller every 200 rows relaxes or tightens escalation.

**Expected gains and judges**
- The only gain-related figures: the CI argument ("Masks genuine +1–3 pp gains") and external benchmark numbers (e.g. EasyOCR 37.92% CER on BanglaWild). There is no per-lever accuracy forecast.
- The words judge, verifier and reranker do not appear in the body. "Qwen3-VL-Reranker" appears only in the title of reference 27. Closest concepts: the option-scoring decision head, the meta-stacker and gated CoT.

### Inferences
Mapping of the PDF's levers to what the team has done since:

| PDF lever | Team status |
|---|---|
| RGBA fix | Adopted (all notebooks composite RGBA on white) |
| Selective multi-order TTA on low-margin items | Adopted, in the form of 5-order tiles on the bottom 30% |
| Meta-stacker | Adopted, as a conditional-logit stacker with letter bias. Not GBDT, and no margin/entropy/OCR features |
| Distillation / fine-tuned small VLM as a second family | Adopted (Qwen3.5-9B rather than Qwen3-VL-8B) |
| Proper 5-fold CV | Partly: a fixed 596-row fold-0 held-out + 5-fold CV of the stacker inside it |
| PriDe | Not adopted |
| OCR sidecar | Not adopted |
| Gated RAG | Not adopted. nb2 hints are ungated; user's RAG script not run |
| Gated thinking / CoT | Not adopted |
| vLLM / llama.cpp | Not adopted |
| 1120 soft tokens | Not adopted (tiles used instead) |
| Qwen3.6-35B / Qwen3.8-27B ensembles | Not adopted. V1 shows Qwen3.8 tried zero-shot: 0.74 on 100 rows |
| Decision head | Not adopted |
| Named external datasets | Not adopted |

- The PDF's speed diagnosis (AutoRound linear_loop) applies to the 26B only. The current 31B bnb pipeline has its own speed problem (next section).

### Gaps
- The PDF cites "unknown_url" (ref 3) for its runtime and statistics calculations, and `eda_summary.json` (not provided) for the taxonomy. These could not be checked.
- Model names and vendor benchmark claims in the PDF (Qwen3.6-35B-A3B, Qwen3.8-27B, Clef, FastDecisionModel) were not verified. That was out of scope for this local-file audit.

## Bugs and risks visible in the files

### Takeaway
Ranked by likely impact:
1. **The 31B pipeline as used for 0.8668 cannot finish 10k questions in 12 h** (see the time section).
2. **neon-cooking quantises the Qwen vision tower to NF4**. I verified this against transformers 5.27.0's matching rule. The user's own script has the fix.
3. **nb2's held-out hints cannot be audited for leakage** (NB1 not provided). One file feeds both training rows and held-out inference.
4. **Low image resolution in the Qwen members**: 448 px max side in nb2; ≈633×633 in neon-cooking.
5. **Selection-on-held-out optimism**: epoch choice, stacker mode and combo are all picked on the same 596 rows.

The suspected train/inference chat-template mismatch is **not** present with the official Qwen3.5-9B template.

### Cited Findings
**Vision tower quantised (neon-cooking)**
- neon-cooking uses `llm_int8_skip_modules=["visual","vision_tower","vision_model","multi_modal_projector","lm_head"]` and installs `-U "transformers>=5.10.1"` — [neon-cooking](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/9819beb5-neon-cooking_1.ipynb)
- In the local transformers 5.27.0, `should_convert_module` skips a module only if a pattern matches "from the start up to a module boundary" (`re.match`) or "as a suffix" (`full_name.endswith(key)`) — [quantizers_utils.py](file:///usr/local/lib/python3.13/site-packages/transformers/quantizers/quantizers_utils.py) lines 26–37.
- Qwen3.5 stores its vision tower as `self.visual` inside `Qwen3_5Model` — [modeling_qwen3_5.py](file:///usr/local/lib/python3.13/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py) line 1383.
- So Linear layers named `model.visual.…` match neither rule and are converted to 4-bit; `lm_head` still matches as a suffix.
- The user's commit 93b181c states the same: "Newer transformers match skip-module names from the start of the module path, so 'visual' no longer matched 'model.visual...' and the vision tower was loaded in 4-bit" — [qwen9b_dora_3080.py](file:///home/user/Lebu-2k/qwen9b_dora_3080.py) lines 429–453.
- The teammate's executed Qwen run logged "transformers 5.26.0" on Kaggle — [62d36c9e](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/62d36c9e-Qwen3.5-9b_3_epoch_fine_tune_Gemma_26B.ipynb)
- The 31B is unaffected: its pre-quantised checkpoint's vision layers are restored to fp16 ("Restored 190 unquantized layers… model.vision_tower…") — [V1](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/632b89e2-V1.ipynb)

**nb2 hint provenance**
- nb2 reads one `rag_hints_train.parquet` both for training rows and for inference on the 596 held-out rows. It reads `clean_external_vqa.jsonl` from NB1, which is not provided — [nb2](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/d27b5743-onneshon_nb2_qwen35_9b_rag_ft_1.ipynb)
- By contrast, the user's look-alike builder uses pool = folds 1–4 + extra for held-out queries and excludes same or near-identical photos — [image_lookalike_jepa.py](file:///home/user/Lebu-2k/image_lookalike_jepa.py) lines 606–690.

**Resolution**
- nb2 uses `MAX_SIDE = 448` for training and inference.
- neon-cooking uses `max_pixels = 401_408`.
- The 31B uses `max_side = 2048` at 560 soft tokens, plus 5×280-token tiles on escalated rows.

**Chat template**
- Rendering the cached official Qwen3.5-9B `chat_template.jinja` locally:
  - A training conversation ends `<|im_start|>assistant\n<think>\n\n</think>\n\nA<|im_end|>`.
  - The inference prompt with `add_generation_prompt=True, enable_thinking=False` ends `<|im_start|>assistant\n<think>\n\n</think>\n\n`, which is consistent.
  - Without `enable_thinking=False` it ends `<think>\n`. nb2's fallback then appends `</think>\n`, giving `<think>\n</think>\n` (single newlines), which would differ from training.
- neon-cooking uses the same `build_prompt_text` for training and scoring (consistent).

**Selection on the held-out set**
- neon-cooking picks the best epoch by held-out rev2 accuracy, then picks the best of 3 combos × 3 bias modes by 5-fold CV on the same 596 rows.
- 31b_heldout picks the best combination on the same CV (with a ≥ +1 point gate) — [neon-cooking](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/9819beb5-neon-cooking_1.ipynb), [31b_heldout](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/dd4af1be-onneshon_31b_heldout.ipynb)

**Smaller issues**
- allah-malum's final blend adds `0.05 * L_txt` to raw logistic-regression decision-function logits. The comment says "Normalize text logits scale" but no normalisation is done — [allah-malum](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/baab07f0-allah-malum.ipynb)
- nb2's first copy of each competition row is always in the original option order. Only the second copy is shuffled.
- vqa_analyze's alignment check stops a submission if train and test agreement differ by more than 10 points.
- The 62d36c9e log shows train 70.0% vs test 70.7% agreement (passes).

### Inferences
- **Vision tower quantisation** probably hurts the fine-detail and OCR slice (~6 of the 25 misses read). Any neon-cooking or teammate Qwen adapter trained with a 4-bit vision tower should be re-checked by counting `Linear4bit` modules whose name contains "visual". If the user's DoRA fix (fp16 vision tower) is real, part of the user-vs-teammate difference could come from this, though both reached 0.7315 on held-out.
- **nb2 hint leakage, if present, would inflate held-out scores.** If NB1 built `img_rag_hint` for held-out rows from a pool containing all 2,976 train rows without excluding the query's own image, the hint could contain the held-out row's own answer. Verify NB1 before trusting any nb2 held-out number. There is also a risk that external rows overlap test, as the user found for 381 extra questions.
- **Unverified loss-scope risk:** `UnslothVisionDataCollator` is constructed without `train_on_responses_only`. If Unsloth's default is to compute loss on all non-image tokens, most of the gradient goes to reproducing the prompt rather than the answer letter. The letter-CE recipes (neon-cooking, 62d36c9e, user DoRA) avoid this.
- **Held-out optimism:** with 596 rows, 1 question = 0.17 points and the 95% CI is about ±2.9 points at 0.85. The best-of-9 choice on the same rows can overstate the gain by roughly a point. The +1-point submit gate in 31b_heldout is about the size of this noise.
- **Stacker calibration shift (unverified):** the stacker's Qwen member is the holdout-mode model (trained on 2,380 rows) on held-out, but the full-mode model (trained on 2,976) on test. Its calibration on test may differ slightly from the temperatures fit on held-out.

### Gaps
- NB1 source code was not provided: hint pool, self-exclusion, and external-data leak check are unknown.
- I did not verify whether Unsloth's `FastVisionModel` 4-bit load keeps the Qwen3.5 vision tower in 16-bit, or what `UnslothVisionDataCollator`'s loss-masking default is. No Unsloth source or log was available.
- The exact transformers version where the skip-module matching changed was not established. I verified 5.27.0 locally; the user's commit asserts the change for "newer transformers".

## Time budgets on 2×T4 and what they imply for Stage 2 (~10k questions in ≤12 h)

### Takeaway
Measured speeds:
- 31B: ≈4.3–4.5 s/q for the whole image at 560 tokens; ≈2.5 s/q at 280 tokens; ≈8.9 s/q for the whole + 4 tiles pass.
- Fine-tuned Qwen3.5-9B: ≈1.0 s/q per T4 (≈0.5 s/q with DP=2).

Arithmetic:
- The 31B at 560 tokens alone would take about 12.3 h for 10k questions, so the 0.8668 configuration (560 base + tiles on 30%) needs roughly 19–20 h. **It does not fit Stage 2.**
- The user's runtime planner's 10k option (280 base + tiles on 17%) fits in about 11.5 h, but scored 0.84 vs 0.88 on eval300.
- Adding Qwen leaves room for tiles on only ~10% (0.833).

So Stage 2 needs a faster primary pass, smarter routing, or a faster serving engine.

### Cited Findings
- 31B whole image at 560: "~4.43 s/row" (allah-malum config comment); "4.50s/img -> Projected 3,947 test runtime: 4.93 hrs" (V1 log); `full560` 4.334 s/q (eval_report) — [allah-malum](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/baab07f0-allah-malum.ipynb), [V1](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/632b89e2-V1.ipynb), [eval_report](file:///root/.claude/uploads/95f06442-97d1-5cd4-b1ea-951ce86994b4/371e264d-eval_report.json)
- 31B other passes (eval_report): `tiles280` 8.907 s/q, `full280` 2.487 s/q, `qwen` 0.642 s/q, `retrieval` 0.067 s/q. Load times: Gemma 87 s, Qwen 99 s. The 300-question eval took 91.4 min. The tile pass in test2h uses whole + 4 crops; I did not confirm how many option orders that timing includes.
- The 31B occupies both GPUs (`max_memory={0:"10GiB",1:"13.5GiB"}`; V1 shows 10.95 / 6.82 GiB allocated), so it cannot run in parallel with another model.
- 26B-A4B baseline: 3,947 rows in 4.94 h (4.506 s/sample), projected to 12.52 h for 10k (PDF and 26B log).
- Qwen3.5-9B LoRA (62d36c9e log):
  - Training 2.75–3.02 s/example on one T4 (epochs at 2.894 / 2.755 / 2.749 s/ex on the holdout GPU).
  - Test scoring "1.02 s/q" on one T4.
  - The whole parallel job (3 epochs on each GPU + per-epoch held-out eval + 3,947 test) took 507.1 min.
- neon-cooking estimates (comments, not logs): "~3.1 s/ex"; "~5.1h parallel training"; identity test pass on 2×T4 "~32 min"; `secs = 0.55` s/q written in meta.
- nb2 estimates (comments): "~3.2h" total, "~2.0 hrs for 398 steps", "~35 min per adapter" for TTA3 over 4,543 questions on DP=2.
- User's runtime plans (eval_report `plans`):
  - "Stage 1 (3,947 q, 11 h)": 560 base + tiles on 60%, eval acc 0.883.
  - "Stage 2 (10,000 q, 11.5 h)": 280 base + tiles on 17%, eval acc 0.84.
  - Same with Qwen: tiles on 10%, eval acc 0.833.
- The PDF's Stage 2 budget: ≤4.140 s/sample average (11.5 h) with a 30-minute load/I/O margin.

### Inferences
**31B with the 0.8668 recipe at 10k (arithmetic from the measured per-question speeds above)**

| Component | Calculation | Time |
|---|---|---|
| Base at 560 | 10,000 × 4.43 s | ≈12.3 h |
| Tiles on 30% | 3,000 × 8.9 s | ≈7.4 h |
| **Total** | | **≈19.7 h** (≈1.6× the 12 h limit) |

Even the base pass alone exceeds the limit.

**Fastest measured 31B plan (eval_report)**

| Component | Calculation | Time |
|---|---|---|
| Base at 280 | 10,000 × 2.49 s | ≈6.9 h |
| Tiles on 17% | 1,700 × 8.9 s | ≈4.2 h |
| **Total** | | **≈11.1 h** + loads |

On eval300 this plan costs ~4 points vs the 560 cascade (0.84 vs 0.883). n = 300, so the CI is about ±4 points.

**Qwen member at 10k**
- About 10,000 × 1.02 s ÷ 2 GPUs ≈ 1.4 h per option order with DP=2 (or ≈1.8 h at 0.64 s/q in one process).
- It must run before or after the 31B, not alongside, so it takes 1.4–2.8 h away from the 31B's budget.
- Fine-tuning would be done offline before Stage 2 (inference-only in the 12 h), assuming adapters may be prepared in advance.

**Implications for Stage 2**
- Two levers are not in any team file: a faster 31B serving path (the PDF's vLLM/llama.cpp proposal; unbenchmarked for the 31B) or a cheaper first pass.
- A cheaper first pass could be the fine-tuned Qwen (≈0.5 s/q DP=2) as Tier-1 router, sending only uncertain items to the 31B.
- The user's eval shows tile escalation saturating around 20%. So routing quality, not escalation volume, is what matters.
- Any judge/verifier or CoT step must fit within roughly 0–1 h of slack after these passes, so at 31B speed it could cover only a few hundred questions.

### Gaps
- No team log measures the 31B tile pass with 5 option orders through the KV-cache path on test. allah-malum's Stage 3 timing was not saved; 8.9 s/q is from the user's test2h, where the option-order count for that pass is unconfirmed.
- No measured vLLM or llama.cpp throughput exists for the 31B or 26B on T4 in any file; the PDF itself says these must be benchmarked.
- No team file measures how long nb2 or neon-cooking actually took on Kaggle (no outputs).
