# Work log: RUET Bangla cultural VQA, Dec 7–10 2026

This log covers everything in this working session. Numbers are held-out accuracy on the team's 596 held-out
questions (fold 0 of StratifiedKFold(5, shuffle=True, random_state=42) on the answer letter) unless marked
otherwise. "300-q" means the user's smaller 300-question check, which is noisier (about ±4 points).

---

## 0. Competition, hardware and ground rules (context)

**Task**
- 5-option multiple-choice VQA (A–E) on Bangladeshi cultural photos, Bangla questions. Metric: accuracy.
- train 2,976 / test 3,947.
- Stage 2: about 10,000 questions in at most 12 h on Kaggle 2×T4, offline, open-weight models only.

**Hardware**
- **RTX 3080 10 GB on WSL2**
  - venv `~/.venvs/wsl-gpu`; `HF_HOME="/mnt/l/Models and Datasets"`.
  - Run folder `/mnt/j/Datathon/Ruet Preli/`:
    - data in `ruet-cse-fest-2-k-27-datathon/`;
    - teammate bundle in `onneshon_offline_bundle/` (`external_vqa/images`, `text_rag/`).
  - The PC is unstable (crashes, power cuts). Advised: `nvidia-smi -pl 220`.
- **Kaggle:** 30 h/week of 2×T4, which can run in parallel with the 3080.

**Scoring method everywhere:** read the model's scores for the 5 letter tokens; no text generation.

**Best system before this session (leaderboard 0.8668)**
- Gemma-4 31B, 4-bit, zero-shot:
  - whole image at 560 tokens;
  - the 30% least-confident questions get whole + 4 quadrant tiles × 5 rotated option orders;
  - a TF-IDF text model as a tie-breaker (weight 0.05).
- Stacked with Qwen3.5-9B LoRA (distilled from the 26B).
- Held-out 0.852–0.854.

**Standing rules**
- Never reuse or repeat the HF token the user pasted earlier (told to revoke it).
- The user's email is private.
- No model identifiers in commits.
- Commits carry the session attribution lines.
- Push only to Lebu-2k branch `claude/great-carson-nhq4rt` and the preli repo `main`.
- No pull requests unless asked.
- Never paste the Kaggle token.

---

## 1. Teammate's plan and VL-JEPA: feasibility on the 3080

The user pasted a teammate's long improvement plan and a VL-JEPA discussion, and asked what is feasible on a 3080.

**Feasible on the 3080:**
- the stricter leak check;
- look-alike photo search;
- the VL-JEPA-style answer predictor (small models on cached embeddings);
- text RAG with bge-m3.

**Not feasible:** anything that trains or runs the 26B/31B. Those need Kaggle 2×T4.

---

## 2. `image_lookalike_jepa.py` (+ `.ipynb`), built for the user's 3080

### Cells

- **Settings:** `NOTEBOOK_ARGS`, used when run as a notebook.
- **Data helpers:** copied from the Qwen script. `answer_text` was added to the answer fields.
- **`Cache` class:** an npz key→arrays store, incremental.
- **Embedding functions:**
  - `embed_images`: SigLIP 2 so400m-patch14-384 `vision_model` last hidden state → `adaptive_avg_pool2d` G×G grid (G=8 used), plus `pooler_output`;
  - `embed_texts_bge`: bge-m3 CLS;
  - `embed_texts_siglip`.
- **`load_data`:**
  - image keys `"comp/{rel}|{filesize}"` and `"ext/{rel}"`;
  - supports `--test_jsonl` / `--test_image_root` via `r["_root"]`.
- **`Emb`:** cache files `emb_img_siglip.npz` or `emb_img_siglip_g{G}.npz`.
- **`write_run`:** outputs in the team npz format.
- **`dhash_map`, `run_selection_ids`:** `run_selection_ids` replicates the Qwen script's extra-question selection (verified identical).
- **`leak_check`:**
  - Rules:
    - image cosine ≥ 0.92;
    - dHash ≤ 6;
    - question cosine ≥ 0.90 with ≥ 3 shared options;
    - same scene (image ≥ 0.80 and question ≥ 0.85);
    - identical question.
  - Writes `extra_clean.jsonl`, `extra_clean_ids.txt`, `leak_report.csv`, `leak_summary.json`, `leak_review.html`.
- **Look-alike kNN:** `neighbours`, `knn_features`, `fit_clogit` (conditional-logit scorer over 8 features), `hint_text` (Bangla hints), `lookalike`.
  - Exclusion `dup_thr` 0.95.
- **VL-JEPA-style predictor:** `make_predictor`, `predictor`.
  - Architecture: predictor transformer over [pred token, question, visual tokens].
  - Y head initialised to identity, with learning rate ×0.05.
  - Loss: cross-entropy over the 5 options + in-batch InfoNCE with duplicate-answer masking.
  - Presets: small 512/3/8, base 768/6/12, large 1024/8/16.
  - Key `siglip2-jepa(-base/-large)`; saves `{key}_seed{s}.pt`.
- **`zeroshot`:** SigLIP option scoring.
- **`main`:**
  - `--steps leak,lookalike,predictor,zeroshot`;
  - `--scopes holdout,test`;
  - `--extra_for_models clean|all|none`;
  - `--cache_from`, `--grid`, `--pred_size`, thresholds.

### Testing (mocks)

- Fixed a zero-shot dimension mismatch from the fake encoders.
- Mock files accidentally created in the repo were removed.
- The base preset with mock dim 64 wasn't divisible by 12 heads: added a clear SystemExit check.
- HF Xet downloads were blocked here: used `HF_HUB_DISABLE_XET=1` for tests.

### Delivered

- Also answered: total text-RAG time, and how to ship the tools to teammates.
- Pushed to the preli repo (commit 8acebac at the time), with README rows.

---

## 3. `qwen9b_rag_3080.py`: text RAG for the Qwen DoRA

### `retrieve`

- Loads rows via `qwen9b_dora_3080.load_rows`.
- `ctx_key = q + "\x1f" + sorted options`.
- Searches the bundle's 315k-chunk FAISS index:
  - 6 queries per question: question + all options, and question + each single option;
  - on the GPU via `reconstruct_n`, else FAISS on the CPU.
- Keeps one chunk per article and excludes Banglapedia (copyright).
- Trims each chunk with a keyword window, to a budget of about 320 Qwen tokens.
- Writes `rag_ctx.jsonl`.

### `train`

- Inputs: `--rag_ctx` and/or `--hints` (look-alike hint files mapped id → ctx_key).
- Patches `Q.build_prompt` to prepend the hint and the header + context.
- Defaults: `--epochs 2 --key qwen3.5-9b-dora-rag --work_dir ft_work_rag`.
- Then runs `Q.main()`.

### Other changes

- `qwen9b_dora_3080.py`: `"answer_text"` added to the answer fields.
- The user asked for a bigger predictor: the base and large presets above.

---

## 4. User support (Dec 7–8)

- **Wrong command:** Qwen-only flags (`--epochs`, `--extra_per_epoch`) passed to the image script. Told to drop them.
- **Sharing the DoRA model:** explained how to share the adapter.
- **Image script after crashes:**
  - The first run had only the predictor, without the leak check or extra data. Rerun fully.
  - All outputs then existed:
    - `preds/siglip2-lookalike__{train,test}`;
    - `siglip2-jepa-base__{train,test}`;
    - `siglip2-zeroshot__{train,test}`;
    - `lookalike_hints_{holdout,test}.jsonl`.
- **Explained `qwen9b_dora_3080.py`:**
  - NF4 4-bit with the vision tower kept unquantised (`".*visual"` skip patterns);
  - DoRA r16;
  - letter-logit cross-entropy, label smoothing;
  - distillation from the 26B;
  - crash-safe resume.
- **Data handling:**
  - how to make a private competition dataset;
  - zipping the images folder is fine (Kaggle unpacks it).
- **Leak-check result:** the current Qwen epoch-3 run trained on **57 test-like extra questions**. Inspect `leak_review.html`; if they are real copies, the final Qwen must be a clean retrain.

---

## 5. Analysis of teammate notebooks `neon-cooking` and `nb2`

**neon-cooking**
- Qwen3.5-9B QLoRA, `bnsys` prompt, 2 epochs, lr 1.2e-4, fp16, competition data only.
- Parallel held-out + full runs on 2×T4; 2 option orders.
- Stacker (temperature, weights, letter bias) with 5-fold CV; picks the best of 9 stacker variants.
- **Bug:** `llm_int8_skip_modules` lacks `".*visual"`, so the vision tower is quantised to 4-bit in transformers 5.27. The user's script already has the fix (commit 93b181c).

**nb2**
- Unsloth LoRA r16, 1 epoch, lr 2e-4, 448 px.
- Look-alike + wiki hints (220/260 characters) with 30% hint dropout.
- 1,600 extra questions per seed; seeds 42/108; 3 option orders (shifts 0, 2, 4).

**Advice**
- Use the teammate's dataset for Qwen training only after our leak check.
- Don't duplicate nb2's RAG run.
- Rerunning the image tools on his dataset changes little.

**Also delivered:**
- an "LLM context" summary of the 3080 work;
- a ViCrop time estimate for the 3080;
- how to send the image tools to teammates (they are model-agnostic: they produce prediction files usable with any stack).

---

## 6. Kaggle kit upload: `onneshon-image-kit`

**Layout**
- `code/` (py, ipynb);
- `img_work/` (`emb_img_siglip_g8.npz` 1.5 GB, `emb_txt_bge.npz`, `emb_txt_siglip.npz`, `extra_clean_ids.txt`, `leak_summary.json`);
- `data/external_vqa_5way_mcq.jsonl`;
- `preds/`;
- `models/siglip2`, `models/bge-m3` (safetensors).

**Build errors fixed**
- A `cp` glob over two bge-m3 snapshots failed.
- The `models` folder was missing.
- Fix: a loop that copies all snapshot files with `cp -L` into one folder, and removes `pytorch_model.bin` when `model.safetensors` exists.

**Also:** a Kaggle CLI upload (`--dir-mode zip`) and a dataset description explaining how to plug the kit into any pipeline.

---

## 7. Deep research: "Bangla VQA next best moves" (Dec 9)

**Four researchers**

- **Model-as-judge** (`model_as_judge.md`): a judge is unlikely to help.
  - Judges are about as accurate as solvers (JudgeBench).
  - Open VLM judges sit near chance (VL-RewardBench).
  - Self-correction hurts multiple choice; debate loses to voting.
  - Cost: 3.6–7.4+ GPU-hours in Stage 2.
  - Only worth testing: Yes/No log-odds as stacker features on low-margin questions.
- **Team pipeline audit** (`team_pipeline_audit.md`):
  - Duplicate uploads are byte-identical.
  - The 0.8668 system as described in section 0.
  - Teammate LoRA held-out by epoch: 0.7013 / 0.7215 / 0.7315.
  - 26B + Qwen stack 0.8104 vs 26B alone 0.7768.
  - 31B speeds: 560 tokens 4.33–4.50 s; 280 tokens 2.49 s; whole + 4 tiles 8.91 s. Qwen 1.02 s per question on one T4.
  - The 0.8668 recipe needs about 19.7 h for 10k questions (does not fit).
  - neon-cooking's vision-tower bug confirmed.
  - nb2's hints couldn't be audited without NB1.
  - Plan-PDF items still unadopted: PriDe, OCR, gated RAG, thinking, vLLM.
- **Inference-time techniques** (`inference_time_techniques.md`):
  - ViCrop: large gains on low-resolution models, small on high-resolution ones.
  - EchoSight and IBA "Ground Then Rank".
  - bge-reranker-v2-m3: Bengali MIRACL 80.0 → 84.63.
  - ReflectiVA needs fine-tuning.
  - PriDe ≈ cheap permutation averaging.
  - VCD's gains are an artefact.
  - Few-shot with images is weak.
- **Training and data** (`training_and_data.md`):
  - Model soups ≈ ensembles, mainly a speed win; PEFT can't merge DoRA.
  - GRPO helps in few-shot settings: 0–2 points here.
  - Datasets:
    - BanglaProtha: no licence found;
    - ChitroJera: open-ended answers, no data licence;
    - CVQA: meant as a test set;
    - Bayanno: no culture content.
  - 31B QLoRA needs about 22 GB, so it must be split across both T4s.
  - RAFT recipe for training with retrieved passages.

**Report:** `reports/Bangla VQA next best moves.md`, "Feed the stack evidence, not judges".
- Recommended next move: gated, reranked text retrieval for Qwen.
- Judge: no.
- Stage-2 rule of thumb: about 1 point per hour of 31B tile time.
- Error mix (31B after tiles, 35 misses on 300-q): about 19 recognition, 7–12 knowledge, 4 text-in-image.
- About 41 of about 95 held-out 31B errors are made at more than 99% confidence.

**Then:** a ranked to-do list for the 3080 and Kaggle, and a context block of everything tried so far.

---

## 8. RAG check without retraining: `rag_rerank_check.py` (Dec 9–10)

**Steps**
- `retrieve`:
  - bge-m3 search (6 queries per question) → about 24 candidates, one per article;
  - **bge-reranker-v2-m3** cross-encoder → keep the best 2;
  - writes `rag_ctx_rr.jsonl` with `rr`, `rr_top`, `rr_second`.
- Score the held-out set with the existing held-out adapter, with and without the passages.
- `stack`: 5-fold CV stacker (base / +ctx / gated), McNemar counts, accuracy by reranker-score quartile.

**Results (user's run)**

| Run | Held-out |
|---|---|
| Qwen without passages | identity 0.7315, 2-view 0.7299 (1.07 s per pass) |
| Qwen with passages | 0.6326 (1.31 s per pass) |

Effect of passages on Qwen alone, by reranker-confidence quartile:

| Quartile | Fixed | Broken |
|---|---|---|
| 1 (lowest) | 4 | 14 |
| 2 | 8 | 24 |
| 3 | 14 | 27 |
| 4 (highest) | 18 | 37 |

- Qwen without passages is weakest exactly where the reranker is most confident (0.617).
- Stack with the 31B (0.8406):

| Stack | Held-out | vs base |
|---|---|---|
| Base | 0.8490 | — |
| + passages | 0.8456 | 2 fixed / 4 broken |
| Gated | 0.8456 | 3 fixed / 5 broken |

  The passages member got weight of about 0.03–0.08. **No gain.**
- The correct answer's text appears in the passages for 25% of questions overall, 39% in the top quartile.
- Verdict: no Kaggle retrain. Optional gated (reranker ≥ 0.4) RAFT-style retrain on the 3080 only; expected 0 to +1 point.

**Also answered:** the check can include nb2's model as a stack member, but scoring his adapter with our script would be unfair (different prompt format).

---

## 9. ViCrop: `vicrop_qwen_check.py` (Dec 10)

**Method**
- Attention from the answer position to the image tokens, read with hooks on Qwen3.5's **8 normal attention layers** (3, 7, …, 31; the other 24 are linear-attention layers).
- Eager attention is switched on only during the attention passes.
- Relative attention = question map ÷ generic-prompt map.
- Pick the best window (sizes 0.35 / 0.5 / 0.65), crop from the original-resolution photo, score [whole + crop].
- Control: a same-size centre crop.
- Crash-safe progress; example images in `vicrop_examples/`; `compare` step for the stack.

**Tested** on a tiny random Qwen3.5 (a side-installed torchvision was needed here).

**User's results (40 questions)**
- 5.3 s per question.
- Base 0.825; ViCrop 0.775; centre crop 0.775 (0 fixed / 2 broken each).
- 8% of photos are no larger than the model's view.
- The red boxes landed on random spots and cut off the subject. Retried with only layers 15 and 19: still bad.
- (Meanwhile a corrupted `train.jsonl` was diagnosed and fixed by restoring the file.)

**Verdict:** ViCrop dropped. Keep the teammate's fixed tiles.

---

## 10. Teammate NB1 outputs analysed (Dec 10)

**Files:** `clean_external_vqa.jsonl` (14,098 rows), `rag_hints_{train,test}.parquet`, `siglip2-opt` and `vljepa-pred` npz files.

**Accuracy**

| NB1 model | Alone | Added to the 31B (0.8389) |
|---|---|---|
| `siglip2-opt` | 0.324 | 0.8406 (1 fixed / 0 broken) |
| `vljepa-pred` | 0.352 | 0.8372 (3 fixed / 4 broken) |

- `vljepa-pred` is memorised on folds 1–4 (0.998). Never fit a stacker on all 2,976 rows with it.

**Hints leak check: clean**
- No self-matches.
- No look-alike similarity ≥ 0.95.
- The correct answer is in a hint for 1.7% of held-out rows vs 1.6% of other rows.
- The hints are weak.

**The user's own image models**

| Model | Alone | Added to the 31B |
|---|---|---|
| JEPA base | 0.344 | 0.8322 (1 fixed / 5 broken) |
| Look-alike | 0.339 | 0.8423 (9 fixed / 7 broken) |
| Zero-shot | 0.329 | 0.8356 (1 fixed / 3 broken) |

**Verdict:** drop all image models from the final pipeline. Keep the leak-check code, which only we have.

---

## 11. Stage-2 routing: `stage2_routing_sim.py` and `stage2_plan_submission.py` (Dec 10)

**Simulation**
- Inputs: `ckpt_31b_heldout.npz` (Lb = first look, Lt = tiled).
  - The loader was fixed for nested-archive and folder layouts.
- Grid: Qwen-first vs 31B-only, the share sent to the 31B, the share tiled.
- Speeds: Qwen 0.51 s per order, 31B 4.43 s, tiles +8.91 s; 0.75 h overhead.

**Results**
- 31B first look 0.8322 → 0.8406 after tiles (tiles: +0.8 point).
- Qwen 2-view 0.7299.

| Plan | Hours for 10k | Held-out |
|---|---|---|
| Today's recipe | 20.5 h (doesn't fit) | 0.8406 |
| **Qwen first, 31B on Qwen's unsure 60%, no tiles** | **11.0 h** | **0.8406** |
| Qwen first, 31B on Qwen's unsure 50% | 9.7 h | 0.8389 |

- Tiles add nothing inside routed plans.
- Recommended Stage-2 design: Qwen on everything, then the 31B works down the questions sorted by Qwen's uncertainty until about 11 h (self-pacing).

**Submission builder**
- Stack fitted on the held-out set; applied to the test set using the 31B test first-look logits (`gemma4_31b_test_base_logits.npy`) and Qwen's test scores.
- Pending: the Qwen test scoring (about 2.3 h on the 3080) and the submission itself.

**Larger model?** No: 2×T4 memory (32 GB) is the limit. Use the saved time for more 31B coverage, a second option order, or a fine-tuned 31B.

---

## 12. 31B fine-tune notebook updated: `gemma31b_dora_train.py/.ipynb` (Dec 10)

**Changes**
- `EVAL_SPLIT = "fold0"`, verified identical to the Qwen script's split.
- Extra data from `extra_clean.jsonl` or `clean_external_vqa.jsonl` (with a warning if not leak-checked), images found automatically, `EXTRA_PER_EPOCH = 2400` per epoch, resumable.
- **LoRA default**; `EVAL_BASE = False` (the base first look is already in the checkpoint).
- Writes `gemma4-31b-ft-full560__train__...npz`.
- Dry-tested on fake folders laid out like Kaggle's.

**Estimates (unmeasured)**
- About 9–12 s per training question (LoRA).
- Competition + 2,400 extra: about 12–16 h of training, 2 sessions, about 15–20 h of quota.
- With `EXTRA_PER_EPOCH = 1200`: about 1 session.

**Steps**
1. Leak-check his set on the 3080.
2. Upload `extra_clean.jsonl`.
3. On Kaggle: 2×T4, Internet on, Save & Run All.
4. Watch the speed line in the first 20 minutes.
5. Resume in session 2 by attaching session 1's output.

---

## 13. Teammate's newer priority list (last message)

- **Clean Qwen (31B teacher):** yes, required. The 31B teacher needs about 3 h of Kaggle for the 2,380 training questions.
- **Second family (Qwen3.5-27B / 35B-A3B) zero-shot:** yes, about 1 h test. It could become the fast "answers first" model.
- **vLLM / llama.cpp benchmark:** high Stage-2 upside, risky, about 2 h.
- **PriDe + disagreement gating:** do the CPU disagreement check first.
- **Suggested order:**
  - CPU: the disagreement check.
  - 3080: Qwen test scoring, then the clean Qwen.
  - Kaggle: 31B fine-tune (one session), second family, 31B teacher, vLLM.
  - Total about 17–26 h of 30.

---

## Files created or changed (both repos unless noted)

**Scripts**
- `image_lookalike_jepa.py/.ipynb`
- `qwen9b_rag_3080.py`
- `qwen9b_dora_3080.py` (small fix)
- `rag_rerank_check.py`
- `vicrop_qwen_check.py`
- `stage2_routing_sim.py`
- `stage2_plan_submission.py`
- `gemma31b_dora_train.py/.ipynb`
- README rows in the preli repo

**Research (Lebu-2k only)**
- `research_notes/Bangla VQA next best moves/` (4 notes)
- `reports/Bangla VQA next best moves.md`
- this log

## Open items

**3080**
- Qwen epoch-3 test scoring (about 2.3 h), then build and submit the Stage-2-plan submission.
- Decide on the 57 leaked rows (`leak_review.html`), then a clean Qwen retrain.
- Leak-check the teammate's `clean_external_vqa.jsonl`.

**Kaggle**
- 31B fine-tune session (watch the speed line).
- Second-family zero-shot.
- 31B teacher scores.
- vLLM probe.
- Rehearsal of the self-pacing Stage-2 notebook (not yet written).

**Ask teammates**
- Fix neon-cooking's vision-tower bug.
- Get nb2's held-out score.
