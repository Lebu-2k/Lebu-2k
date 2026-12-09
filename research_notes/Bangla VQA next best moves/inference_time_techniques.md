# Inference-time techniques for multiple-choice VQA (Gemma-4 31B / Qwen3.5-9B on 2×T4, letter-probability scoring)

How these notes were made: arxiv.org, openreview.net, aclanthology.org and openaccess.thecvf.com were blocked from this session. Full paper texts were read through the Hugging Face Papers markdown copy of each arXiv HTML page (`huggingface.co/papers/<id>.md`), plus official GitHub READMEs and code and HF model cards. Links below point to the canonical arXiv/GitHub pages. Numbers marked "(secondary)" come only from search-engine summaries or third-party reviews and were not checked against the paper.

Budget reference used throughout (my arithmetic, not a source): 12 h × 3600 s ÷ 10,000 questions ≈ **4.3 s of wall-clock per question for the whole pipeline** on 2×T4. If Gemma-4 31B (4-bit) fills both T4s, every extra full Gemma forward pass over the image plus prompt costs about the same as one of the team's current scoring passes.

---

## 1. ViCrop ("MLLMs Know Where to Look", ICLR 2025): what it is, measured gains, and what it costs on Gemma/Qwen with HF transformers on T4

### Takeaway
ViCrop is training-free. It uses the model's own attention (or gradients) to pick one crop and appends that crop's image tokens to the full image. Gains are large on low-resolution 2023 models: LLaVA-1.5 TextVQA 47.8→55.2–56.1, V* 42.4→62.3. They shrink to about +3.5 points on a higher-resolution model (LLaVA-NeXT). The cheapest variant, rel-att, needs one extra forward pass, attention weights from one layer, and a third pass carrying the crop. Gradient variants need a backward pass, which is unrealistic for a 31B model on T4s. On the Gemma/Qwen setup, the main practical obstacle is getting attention weights without materialising full eager attention for every layer.

### Cited Findings
- **Method.** Three variants. *rel-att*: answer-to-image attention at a chosen layer, divided by the same attention under a generic prompt, which needs a second forward pass. *grad-att*: attention weighted by the gradient of the log max-probability at the first answer token. No second forward pass, but a backward pass. *pure-grad*: the input-image gradient's L2 norm with an edge mask. The crop is chosen by sliding windows at 1–2× the model's input resolution, then resized to input resolution, and its tokens are **concatenated with the original image tokens** to keep global context. — [Zhang et al., arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **Main results (Table 2, no training), base → rel-att / grad-att / pure-grad:**
  - LLaVA-1.5 (Vicuna-7B): TextVQA† 47.80 → 55.17 / 56.06 / 51.67; V* 42.41 → 62.30 / 57.07 / 46.07; POPE 85.27 → 87.25 / 87.03 / 86.06; DocVQA 15.97 → 19.63 / 19.84 / 17.70.
  - LLaVA-1.5 on benchmarks with large objects, base → rel-att: AOKVQA 59.01 → 60.66; GQA 60.48 → 60.97; VQAv2 75.57 → 76.51.
  - InstructBLIP: TextVQA 33.48 → 45.44 / 45.71 / 42.23; V* 35.60 → 42.41 / 37.70 / 37.17.
  - † TextVQA was run without the provided OCR tokens. — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **Higher-resolution model (App. D).** LLaVA-NeXT (Mistral-7B) TextVQA 65.17 → 68.65 and V* 58.11 → 61.78 with rel-att. The gain is much smaller than on LLaVA-1.5. — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **Layer choice (Table 3).** Averaging attention over all layers instead of a tuned layer changes TextVQA by only +0.28 for rel-att and +0.20 for grad-att on LLaVA-1.5. The authors call averaging "a suitable choice in the absence of any data for selecting a layer". — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **Very large images (V*, >1K px).** A two-stage scheme computes importance per sub-1024×1024 block, then crops. It is essential for LLaVA-1.5 (rel-att V* 62.30 with it vs 47.64 without) but hurt grad-att and pure-grad for InstructBLIP. — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **Generic external crops are weaker (Table 4, TextVQA, LLaVA-1.5).** SAM 49.42, YOLO 48.84 and CLIP 48.55, against rel-att 55.17 and base 47.80. — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **Overhead (Table 4, RTX A6000).** GPU overhead for LLaVA-1.5 is rel-att 1.16 s, grad-att 0.89 s and pure-grad 2.36 s, against 0.17 s per generated answer token. InstructBLIP: 0.28 / 0.29 / 0.60 s. "Computing the visual cropping with rel-att takes the time of generating only 5 tokens." The overhead is constant in answer length. — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **ViCrop vs SEAL (App. E).** ViCrop is faster: 1.88 s vs 4.44 s per question on 100 TextVQA samples on one A6000. SEAL still wins on V* (75.30 vs 62.30). — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **Stated limitations.** Relation and counting questions are hard for ViCrop because it focuses on only one region. Added visual tokens and time overhead are also listed. — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)
- **Official code.**
  - Qwen-2.5-VL support has been added. `qwen2_5_methods.py` runs **two full forward passes with `output_attentions=True`**, one for the question and one for a generic prompt. It reads `attentions[ATT_LAYER][0, :, -1, img_start:img_end]` and averages over heads, with `ATT_LAYER = 22` ("feel free to try other layers").
  - The LLaVA path loads with `attn_implementation="eager"`, and the Qwen path caps images at `max_pixels = 256*28*28`.
  - The repo installs a *modified* transformers fork.
  - [mllms_know repo](https://github.com/saccharomycetes/mllms_know); [qwen2_5_methods.py](https://github.com/saccharomycetes/mllms_know/blob/main/qwen2_5_methods.py); [run.py](https://github.com/saccharomycetes/mllms_know/blob/main/run.py)
- **Third-party criticism.** ZoomEye's authors report that ViCrop's ("MKWTL") performance "degrades significantly" from HR-Bench 4K to 8K and that it enables only "a second glance". The FOCUS paper lists dependence on full attention weights as a limitation. — [ZoomEye, arXiv 2411.16044](https://arxiv.org/abs/2411.16044); FOCUS via search summary (secondary) [arXiv 2506.21710](https://arxiv.org/abs/2506.21710)

### Inferences
- **Fit with letter-probability scoring.** rel-att only needs the attention row of the *last prompt token*, the position where the A–E letter logits are read. That position already exists in the team's scoring pass. The minimum cost is therefore:
  1. One generic-prompt pass per image. It can be cached per image when several questions share an image.
  2. One re-score pass with the crop's tokens appended.
- **Possible saving on the hard 30%.** One targeted crop could replace the 4 blind corner tiles. That trades 4 tile encodings for 1 crop encoding plus 1 generic pass. Whether this is a net saving depends on how the tiles are currently batched.
- **Attention memory on T4.** With `output_attentions=True`, HF returns full (heads × seq × seq) attention for every layer, and SDPA/flash kernels cannot return weights, hence eager.
  - For a ~1.5k-token multimodal prompt and ~32 heads, that is ≈144 MB per layer in fp16. Over ~60 layers it is several GB, on top of a 31B 4-bit model that already fills two 16 GB T4s.
  - Practical workaround (not from the paper): register a forward hook on one or a few chosen decoder layers. Recompute only the last-token query against the image-token keys (q·Kᵀ for one row). Leave SDPA on for everything else.
- **Gemma sliding-window layers.** Gemma-family models interleave local (sliding-window) and global attention layers. The chosen layer must be a *global* layer, or the last token may not attend to all image tokens. This is an assumption from Gemma-2/3 design. I did not verify Gemma-4 31B's layer layout.
- **Gradient variants.** grad-att and pure-grad need a backward pass through the LLM. For Gemma-31B in 4-bit on T4 this is likely infeasible within the 4.3 s/question budget, and memory-risky. For Qwen3.5-9B it is possible but roughly doubles or triples the cost of a pass. rel-att is the only sensible variant here.
- **Expected size of the gain.** The team's images are probably far smaller than V* images (avg 2246×1582) or HR-Bench images (4K/8K). Gemma/Qwen-class models also already see more pixels than LLaVA-1.5's 336 px. Gains should therefore be closer to the LLaVA-NeXT figure (+3–4 points on detail-heavy sets) than the LLaVA-1.5 figures.
- **Ceiling.** Fine-detail/text errors are ~6 of 25 misses (~24%). Even fixing a third of them would remove ~8% of errors, which is about +1 point at ~85–88% accuracy. This is an order-of-magnitude estimate, not a measurement.
- **Qwen3.5-9B's ≤633×633 cap.** A crop resized to that cap gives roughly (crop scale)² more pixels on the region. This is the mechanism by which zooming helps, so ViCrop-style crops are probably more valuable for Qwen than for Gemma.

### Gaps
- I found no ViCrop results on Gemma-family models, Qwen3/3.5, or any MCQ benchmark scored by letter probabilities. All headline results use open-ended or short answers.
- The repo announces "New results on Qwen-2.5-VL" as "to be released". I found no published Qwen-2.5-VL accuracy numbers.
- I did not find a measurement of rel-att *without* the generic-prompt normalisation, which would save one pass.

---

## 2. Other zoom / visual-search methods (V*/SEAL, ZoomEye, DeepEyes, Zoom-Refine, DC², RAP, simple tiling): which give training-free gains, and at what cost

### Takeaway
- **Need training:** SEAL/V* and DeepEyes. DeepEyes is an RL-trained Qwen2.5-VL-7B (V* 71.2→90.1) and uses multi-turn generation with tool calls, so it does not drop into a single-pass letter-probability pipeline.
- **Training-free:** ZoomEye, Zoom-Refine, DC² and RAP. All were proven on high-resolution benchmarks: V* averages 2246×1582, and HR-Bench is 4K/8K.
- **ZoomEye** gives the largest training-free gains (e.g. Qwen2.5-VL-3B V* 77.0→89.0). It needs about 5–8 search steps per question, each with several confidence forward passes. That is far beyond a 4.3 s/question budget for a 31B model on T4s.
- **Blind tiling vs targeted crops:** the evidence favours targeted crops over generic or blind ones, but the margins on modest-resolution images are unknown.

### Cited Findings
- **ZoomEye (training-free tree search).**
  - The image is a tree, and children are zoomed sub-regions. The MLLM ranks nodes with confidence scores computed from Yes/No-type logits (softmax of two logits). It stops when answering confidence ≥ τ (0.6–0.8).
  - Results, overall scores (V* / HR-4K / HR-8K):
    - LLaVA-v1.5-7B: 48.68 → 83.25 / 36.13 → 53.25 / 32.13 → 50.75.
    - Qwen2.5-VL-3B: 76.96 → 89.01 / 65.88 → 70.13 / 62.88 → 68.38.
    - LLaVA-OV-7B: 75.39 → 90.58 / 63.0 → 69.63 / 59.75 → 69.25.
    - InternVL2.5-8B: 69.11 → 84.82 / 66.0 → 75.13 / 57.38 → 73.63.
  - Average search steps: 8.20, 5.71 and 5.02 with 4, 9 and 16 sub-regions.
  - Accuracy is 93.45% when the zoom box covers the target vs 54.55% when it misses.
  - MME-RealWorld is mixed (LLaVA-OV-7B): some subtasks gain (+12.9 on color, +11.2 on intention), but remote-sensing position drops −12.95 and attention −3.23.
  - Comparison at 7B LLaVA-v1.5 (V* / HR-4K / HR-8K): DC² 57.60 / – / 39.50; ViCrop ("VisCrop") 62.30 / 46.25 / 35.75; ZoomEye 83.25 / 53.25 / 50.75.
  - Against V* search at 224 px input, ZoomEye scores 81.58 vs 75.39 on V*.
  - [Shen et al., arXiv 2411.16044](https://arxiv.org/abs/2411.16044)
- **DeepEyes (RL-trained, not inference-only).**
  - Qwen2.5-VL-7B, overall scores: V* 71.2 → 90.1; HR-Bench-4K 68.8 → 75.1; HR-Bench-8K 65.3 → 72.6.
  - The model decides after each CoT step whether to zoom (crop by generated box) or answer.
  - Same table: SEAL (7B) V* 75.4, DyFo (training-free) 81.2, ZoomEye-7B 90.6, Qwen2.5-VL-32B 87.9.
  - [Zheng et al., arXiv 2505.14362](https://arxiv.org/abs/2505.14362)
- **SEAL / V\*.** Needs separately trained search and VQA models. V* 75.3, but TextVQA only 36.30 vs 55.17 for LLaVA-1.5+rel-att. Inference 4.44 s per question vs ViCrop 1.88 s on A6000. — [ViCrop App. E, arXiv 2502.17422](https://arxiv.org/abs/2502.17422); [V*, arXiv 2312.14135](https://arxiv.org/abs/2312.14135)
- **Zoom-Refine (training-free).** The model answers on a downsampled image, emits a normalised bounding box, then re-answers ("self-refine") with the high-resolution crop. Reported gains, all (secondary):
  - InternVL3-78B on MME-RealWorld reasoning: +3.60 Avg and +4.39 Avg-C. InternVL2.5-78B: +4.37 Avg and +5.07 Avg-C.
  - HR-Bench 8K: +5.0 (InternVL3-78B) and +2.9 (InternVL2.5-78B).
  - MME-RealWorld reasoning with InternVL3-78B: Zoom-Refine 53.22 vs DC² 50.35 vs ZoomEye 50.30.
  - [arXiv 2506.01663](https://arxiv.org/abs/2506.01663); [alphaXiv overview](https://alphaxiv.org/abs/2506.01663)
- **DC² (training-free).** Recursively divides the high-resolution image, captions patches with the MLLM, and combines the text. The SOTA MLLM scores 63% on HR-Bench vs humans' 87%. — [Wang et al., arXiv 2408.15556](https://arxiv.org/abs/2408.15556)
- **RAP (training-free Retrieval-Augmented Perception).** Retrieves query-relevant crops with a retriever, keeps their spatial layout, and picks the number of crops by confidence ("RE-Search"). LLaVA-v1.5-13B: "+43% on V* Bench and +19% on HR-Bench". — [arXiv 2503.01222](https://arxiv.org/abs/2503.01222)
- **Blind vs targeted crops.** In ViCrop's study, generic crops from SAM, YOLO or CLIP gave +0.8 to +1.6 on TextVQA, against +7.4 to +8.3 for attention-guided crops (LLaVA-1.5). — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422)

### Inferences
- **What fits letter-probability scoring.** Methods that need free-form generation of boxes or reasoning (Zoom-Refine, DeepEyes, SEAL) require a generation step before scoring. ZoomEye's confidence scores are logit-based and so compatible with letter-probability scoring, but it costs many passes.
- **ZoomEye-lite, the cheapest compatible variant.** Score the full image plus 4 quadrant crops, which the team effectively already does with corner tiles. Then zoom one level deeper only into the tile whose letter distribution is most confident, or most different from the full-image distribution. This is an untested heuristic, not a published method.
- **Qwen3.5 boxes.** Qwen-family models are trained for grounding with box output, so a Zoom-Refine-style "predict box → crop → re-score letters" step is plausible on the Qwen3.5-9B side. It costs one short generation (~20–30 tokens) plus one re-score pass. I could not verify how good Qwen3.5-9B's grounding is.
- **Expected size of the gain.** All big numbers come from V* and HR-Bench, where the targets are tiny objects in 2K–8K images. For Bangla cultural photos, which are likely web-sized, and for errors that are mostly *recognition* rather than *perception* (13/25 are place/person identity), zoom methods address at most the ~6/25 fine-detail/text misses.
- **Budget.** At ~5–8 search steps × several passes per step, ZoomEye on Gemma-31B for 10k questions is far outside 12 h on 2×T4. Restricting it to a small low-margin subset (e.g. ~5% of questions) with Qwen-9B could fit.

### Gaps
- I found no zoom/visual-search evaluation on a cultural or landmark-recognition MCQ benchmark, nor any on Gemma-family models.
- Zoom-Refine's numbers were not verified in the paper (arXiv blocked). Its code is at github.com/xavier-yu114/Zoom-Refine (not inspected).
- No per-question latency figures were found for ZoomEye, only search-step counts.

---

## 3. EchoSight (Findings EMNLP 2024): image-first retrieval plus reranking, its Encyclopedic-VQA/InfoSeek numbers, and how much reranking adds

### Takeaway
EchoSight first retrieves Wikipedia entities by image-to-image similarity (EVA-CLIP-8B), then reranks sections with a *trained* BLIP-2 Q-Former reranker. Reranking is where almost all of the gain comes from:
- E-VQA Recall@1 rises 13.4 → 36.5, and VQA accuracy rises ≈19.4 → 41.8 (the accuracy figures are secondary).
- InfoSeek Recall@1 rises 45.6 → 53.1, and accuracy ≈27.7 → 31.3.

A 2026 training-free follow-up ("Ground Then Rank", IBA) does slightly better without training: the MLLM picks the entity from a list of candidate names, then an off-the-shelf BGE text reranker chooses the section. This maps closely onto the team's main error type, which is recognising a Bangladeshi place or person and then making a second hop.

### Cited Findings
- **Pipeline and headline results.** Two stages: retrieval using "visual-only information", then reranking of candidate articles and sections by relevance to the combined image+text query. Headline: **41.8% on Encyclopedic-VQA and 31.3% on InfoSeek**. — [Yan & Xie, arXiv 2407.12735](https://arxiv.org/abs/2407.12735)
- **Without reranking (secondary).** E-VQA accuracy 19.4% → 41.8% with reranking; InfoSeek 27.7% → 31.3%. Comes from a third-party review, not checked against the paper's table. — [Liner review](https://liner.com/review/echosight-advancing-visuallanguage-models-with-wiki-knowledge)
- **Reranker training.** The reranker is a BLIP-2 Q-Former model trained on E-VQA and its 2M-article knowledge base, with optional EVA-CLIP hard negatives. The knowledge bases are 2M articles for E-VQA and a 100k-article subset for InfoSeek. — [EchoSight GitHub README](https://github.com/Go2Heart/EchoSight)
- **Independent retrieval re-measurement (same EVA-CLIP-8B top-20 candidates).**
  - E-VQA Recall@1/3/5/10/20: EVA-CLIP 13.4 / 26.1 / 31.9 / 41.8 / 48.8 → EchoSight rerank 36.5 / 45.3 / 47.9 / 48.8 / 48.8.
  - InfoSeek: 45.6 / 63.1 / 68.6 / 74.6 / 77.9 → 53.1 / 69.4 / 73.9 / 77.4 / 77.9.
  - Ceiling: the correct entity is in the top-20 only 48.8% (E-VQA) and 77.9% (InfoSeek) of the time.
  - [Ma et al., "Ground Then Rank", arXiv 2606.23881](https://arxiv.org/abs/2606.23881)
- **Training-free IBA (identify-before-answer).**
  - Pipeline: Qwen2.5-VL-7B is shown the query image plus the 20 candidate entity *names*, each with its image-similarity score, in an A/B/C… option prompt, and returns its top-3. bge-v2-m3 then reranks those entities' sections. Final score = α·ID + β·visual-sim + γ·text-relevance.
  - Recall@1: E-VQA 35.5 vs EchoSight 36.5; InfoSeek 58.4 vs 53.1.
  - Answer scores: E-VQA 43.6 (IBA-Qwen) / 43.2 (IBA with Llama-3.1-8B) vs EchoSight 41.9 and ReflectiVA 38.6. InfoSeek 37.2 / 37.8 vs ReflectiVA 36.4 and EchoSight 33.8.
  - Setting all fusion weights to 1 costs only −0.6 (E-VQA) and −2.1 (InfoSeek) Recall@1.
  - [arXiv 2606.23881](https://arxiv.org/abs/2606.23881)
- **Candidate names make identification much easier.**
  - E-VQA grounded subset: correct entity 40.2% with candidate names vs 25.5% with open-ended naming.
  - InfoSeek (sample): 73.2% vs 45.8%.
  - GPT-5.2: 23.4% → 58.0%.
  - [arXiv 2606.23881](https://arxiv.org/abs/2606.23881)
- **Section choice matters once the entity is right.** On the E-VQA grounded subset, EchoSight identifies the entity slightly more often (77.8% vs 75.7%) but scores lower (66.4 vs 70.5). Swapping IBA's text reranker for EchoSight's multimodal reranker lowers the score to 63.2/62.2. When both methods find the right entity, the scores are 88.2 (IBA) vs 79.6 (EchoSight). — [arXiv 2606.23881](https://arxiv.org/abs/2606.23881)
- **Cost.** IBA's BGE reranker reads ≈4.8k tokens per question (24.7 sections × ~192 tokens). EchoSight's reranker encodes ≈165 sections, ≈28k tokens, which is "6–7× more text". The identification prompt is ≈256 visual tokens plus 70–100 text tokens. — [arXiv 2606.23881, App. G](https://arxiv.org/abs/2606.23881)
- **Prompting alone is not a reliable reranker.** Putting top-5 articles in one prompt and asking the model to pick is unstable (1Stage-LLaVA collapses to 4.0 on E-VQA). For Qwen2.5-VL, giving full articles raised E-VQA from 21.2 (no retrieval) to 35.6. — [arXiv 2606.23881](https://arxiv.org/abs/2606.23881)

### Inferences
- **Mapping to the team.** The SigLIP-2 look-alike retrieval is the "image-first" stage. What is missing is the *identification* step:
  1. Turn the top-k retrieved look-alikes into a list of **candidate entity names** (place or person).
  2. Have Gemma or Qwen score that list with letter probabilities, which the pipeline already does well.
  3. Retrieve and rerank Wikipedia text *about the chosen entity* for the second hop (place → district, singer → band).
  IBA is training-free, so EchoSight's trained Q-Former reranker is unnecessary.
- **Extra cost per question.** About one short multimodal pass (image plus ~20 names, cheaper than an MCQ pass if the image KV cache is reused), plus a ~0.5B-parameter text reranker over a few thousand tokens. This is likely affordable if limited to questions whose wording implies identity ("which place/district/band…").
- **Coverage pitfall.** The method only works when the correct entity is among the candidates. IBA's top-20 recall ceiling is 48.8% (E-VQA) and 77.9% (InfoSeek). The team's look-alike index must actually contain Bangladeshi places and people for this to help.

### Gaps
- EchoSight's own without-rerank ablation table could not be verified (arXiv blocked). The 19.4 and 27.7 figures are secondary.
- No KB-VQA results were found for Bengali or other low-resource-language knowledge bases, or for MCQ-format answers.

---

## 4. bge-reranker-v2-m3 cross-encoder reranking: measured multilingual and Bengali gains, and cost per query

### Takeaway
There is official evidence for Bengali. On MIRACL, reranking bge-m3's top-100 lifts **Bengali nDCG@10 from 80.0 to 84.63** (+4.6) and the 18-language average from 67.91 to 72.84 (+4.9). The model is initialised from bge-m3, so it is small (XLM-R-large class). It runs in fp16 on a T4, and its cost scales with (#passages × passage length). It was used successfully off-the-shelf as the section reranker in the training-free IBA KB-VQA pipeline.

### Cited Findings
- **MIRACL (official card image; reranks top-100 from bge-m3; inference length 1024; bge-m3 itself at 512+512), nDCG@10:**
  - bge-m3: bn 80.0, avg 67.91.
  - bge-reranker-v2-m3: bn 84.63, avg 72.84; hi 59.3 → 68.25; te 86.2 → 89.36; en 59.6 → 63.45.
  - bge-reranker-v2-gemma (2B): bn 85.15, avg 73.39.
  - bge-reranker-v2-minicpm-28 layerwise: bn only 64.87, *below* the bge-m3 retriever.
  - [BAAI/bge-reranker-v2-m3 model card](https://huggingface.co/BAAI/bge-reranker-v2-m3) (MIRACL table at `assets/miracl-bge-m3.png`)
- **Model card description.** Base model bge-m3. Described as "Lightweight reranker model, possesses strong multilingual capabilities, easy to deploy, with fast inference". `use_fp16=True` "speeds up computation with a slight performance degradation". The example uses `max_length=512`. — [model card](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- **Throughput.** Pinecone benchmarked bge-reranker-v2-m3 on T4, L4, A10 and L40s. FP32 → FP16 nearly doubled throughput, and a TensorRT engine added ~60% more (secondary summary; absolute numbers not retrieved). — [Pinecone blog](https://www.pinecone.io/blog/optimizing-retrieval-inference/)
- **Latency.** One 2026 paper reports ≈276 ms mean latency to score 200 candidates at batch 128. GPU not stated in the snippet; secondary. — [arXiv 2610.15642](https://arxiv.org/abs/2610.15642)
- **Use in KB-VQA.** IBA uses "bge-v2-m3" off-the-shelf as its section reranker (~4.8k tokens per question), and it beats EchoSight's trained multimodal reranker on answer quality (70.5 vs 63.2 when swapped into the same pipeline). — [arXiv 2606.23881](https://arxiv.org/abs/2606.23881)

### Inferences
- **Cost estimate (my arithmetic).** Reranking 20–30 passages of ~200–300 tokens is ≈5–9k tokens through a ~0.56B encoder, ≈6–10 TFLOP. At realistic T4 fp16 throughput that is a few hundred ms per question, so roughly 0.5–1.5 GPU-hours per 10k questions. Pre-computing it, or running it on one T4 while the other is idle, keeps it off the critical path.
- **Size of the effect.** The bn gain (+4.6 nDCG@10) is on top of an already strong bge-m3 retrieval. For the team, the effect on VQA accuracy depends on how often the right snippet is present but ranked below the injected top-k. Measure hit@k of the gold entity or answer before and after reranking on the validation set.
- **Language mismatch.** MIRACL-bn uses Bengali queries over Bengali Wikipedia. If the team's queries are Bengali questions and the corpus mixes English and Bengali Wikipedia, cross-lingual reranking quality is not covered by the MIRACL number.
- **Query construction.** Following IBA, the strongest query is "question + identified entity name" rather than the raw question, because the cross-encoder cannot see the image.

### Gaps
- No absolute T4 pairs-per-second figure was found.
- No Bengali *VQA*/RAG end-task accuracy using this reranker was found, only retrieval nDCG.
- No cross-lingual (Bengali query → English passage) reranking numbers were found.

---

## 5. ReflectiVA (CVPR 2025): retrieval-need and relevance tokens, gains vs always-retrieve, and evidence for cheap proxies

### Takeaway
ReflectiVA needs fine-tuning: four new tokens, GPT-4-annotated passages, and two-stage training on LLaVA-MORE / LLaMA-3.1-8B. Its own ablation says that on knowledge-heavy datasets, always retrieving costs only a "minor" drop vs the learned retrieval decision. Most of its value comes from filtering passages for relevance and from keeping general-VQA performance intact.

For training-free substitutes:
- Text-only evidence supports gating retrieval with a threshold tuned on a dev set: popularity-gated retrieval was +5.3 points on PopQA over any always/never strategy.
- NLI-style relevance filtering prevents RAG from hurting, at the price of dropping some good passages.
- In culture VQA (RAVENEA), RAG gains shrink and can turn negative for larger VLMs, which argues for gating hints for a 31B model.

### Cited Findings
- **Mechanism.** Adds `<RET>/<NORET>` (is retrieval needed?) and `<REL>/<NOREL>` (is this passage relevant?). At test time:
  1. One token decides whether to retrieve.
  2. If retrieving, one relevance token is emitted *per retrieved passage* (one forward pass each).
  3. The answer is generated from the passages marked `<REL>`.
  — [Cocchi et al., arXiv 2411.16863](https://arxiv.org/abs/2411.16863)
- **Training.** Two-stage, two-model training on LLaVA-v1.5 architecture with LLaMA-3.1-8B (LLaVA-MORE) and CLIP ViT-L/14@336. Passage labels come from GPT-4 prompted with captions from three captioners. The data mix covers E-VQA, InfoSeek and LLaVA-Instruct (as no-retrieval cases). A single model trained on LLaMA-3.1-generated labels "fails to achieve competitive performance". — [arXiv 2411.16863](https://arxiv.org/abs/2411.16863)
- **Results.** E-VQA single-hop 35.5 (visual retrieval, no reranker), rising to 40.6 with EchoSight's reranker. InfoSeek 40.1 (textual retrieval mode). For comparison, Self-RAG reaches 18.8 and 4.6 in the same visual mode. — [arXiv 2411.16863](https://arxiv.org/abs/2411.16863)
- **Always-retrieve ablation.** Forcing `<RET>` "causes only a minor performance degradation, given that both datasets are designed to require external knowledge". Exact numbers are in Table 5, which is an image and could not be read. Reflective-token accuracy is ">85% for all reflective tokens" on an 11k-sample set of E-VQA, InfoSeek and GQA. — [arXiv 2411.16863](https://arxiv.org/abs/2411.16863)
- **General benchmarks.** ReflectiVA "incurs only a minor performance reduction" vs the original LLaVA on standard MLLM and VQA benchmarks, and outperforms Wiki-LLaVA there. — [arXiv 2411.16863](https://arxiv.org/abs/2411.16863)
- **Independent re-run.** Running ReflectiVA's released model in the same pipeline gives E-VQA 38.6 and InfoSeek 36.4. The training-free IBA beats it (43.6 / 37.8). — [arXiv 2606.23881](https://arxiv.org/abs/2606.23881)
- **Cheap proxy, retrieval gating.** "Adaptive Retrieval" retrieves only when entity popularity is below a threshold chosen on a dev set to maximise accuracy, set per relation type. Best PopQA result: 46.5%, "5.3% higher than any non-adaptive method" (GPT-3 davinci-003). Larger models need retrieval less often. — [Mallen et al., ACL 2023, arXiv 2212.10511](https://arxiv.org/abs/2212.10511)
- **Cheap proxy, relevance filtering.** Filtering out passages that an NLI model says do not entail the question-answer pair "is effective in preventing performance reduction, but at a cost of also discarding relevant passages". Fine-tuning on a mix of relevant and irrelevant contexts makes the model robust with as few as 1,000 examples. — [Yoran et al., arXiv 2310.01558](https://arxiv.org/abs/2310.01558)
- **Culture VQA.**
  - Culture-aware retrieval raises average cVQA accuracy from 67.7% to 71.5% (fine-tuned CaCLIP retriever).
  - "Larger models show marginal or even negative returns from RAG integration": DeepSeek-VL2's smallest model gains ≈+5%, its largest loses ≈−6%.
  - On the captioning task, Gemma3 models show the smallest relative improvement (~+7%).
  - Numbers are from v1; v2 reports +6% cVQA on average.
  - [RAVENEA, arXiv 2505.14462](https://arxiv.org/abs/2505.14462)

### Inferences
- **Training-free analogues of ReflectiVA's two decisions, with the letter-probability pipeline:**
  - *Need retrieval?* Run each question both **with and without** hints, which the team may already partly do. Feed both letter distributions plus the retrieval similarity scores (SigLIP top-1 similarity, bge-m3 score, reranker score) into the stacker. The stacker then learns the gate, which is a learned version of Mallen-style thresholding. The extra cost is one pass per question where hints are used.
  - *Is the passage relevant?* Use the bge-reranker score with a threshold, or ask Gemma/Qwen a yes/no relevance question and read its probability. The latter mirrors `<REL>` scoring but costs one pass per passage, so cap it at 2–3 passages.
- **Hint dropout for Qwen3.5-9B.** Training the fine-tune with a mix of correct, irrelevant and absent hints is the Yoran-style fix for over-trusting hints. This is a training-time change, but a cheap one.
- **Gemma-31B.** RAVENEA's scale finding suggests that a strong 31B model is more likely to be *misled* by weak hints than a 9B one. A gate is therefore probably worth more on the Gemma side. This is extrapolated from other model families.

### Gaps
- ReflectiVA's Table 5 numbers (always-RET, no-REL, random-passage, never-retrieve) could not be read; they are an image in the HTML.
- No paper was found that tests similarity-threshold gating or hint dropout specifically for VLM MCQ answering.

---

## 6. PriDe (ICLR 2024): letter-prior debiasing, its gains, and how it relates to permutation averaging

### Takeaway
PriDe estimates each model's prior preference for option letters, using full cyclic permutation on a small fraction of test questions (e.g. 5%), and divides that prior out for the rest at ×1 cost. It is mainly a *cost-saving approximation* of permutation averaging. Full cyclic permutation (×n cost) gives the larger accuracy gains: MMLU llama-30B goes 53.1 → 57.2 with cyclic vs 54.0 with PriDe-5%. The team already averages over option orders and has a stacker with letter bias, so PriDe is largely subsumed. Its remaining uses are listed under Inferences.

### Cited Findings
- **Cause of selection bias.** Modern LLMs prefer particular option IDs, and this "primarily stems from LLMs' token bias", meaning prior mass on A/B/C/D tokens. Studied with 20 LLMs on three benchmarks (MMLU, ARC, 5-option CSQA). Example on balanced MMLU: llama-30B picks A/B/C/D 34.6 / 27.3 / 22.3 / 15.8% of the time. — [Zheng et al., arXiv 2309.03882](https://arxiv.org/abs/2309.03882)
- **Method.** Assume P_observed(letter) ∝ P_prior(letter) · P_debiased(content). Estimate the prior on K test samples (α = K/|D|) by cyclic permutation, average it into a global prior, and divide it out on the remaining samples. No labels are needed. — [arXiv 2309.03882](https://arxiv.org/abs/2309.03882)
- **Results (0-shot MMLU, accuracy):**

  | Model | Default (×1) | Cyclic perm (×4) | PriDe 5% (×1.15) | PriDe 40% (×2.2) | PriDe 80% (×3.4) |
  |---|---|---|---|---|---|
  | llama-30B | 53.1 | 57.2 | 54.0 | 55.1 | 56.4 |
  | llama-2-7B | 35.8 | 46.6 | 40.2 | 42.6 | 45.3 |
  | llama-2-70B | 64.0 | 66.6 | 64.3 | 65.2 | 66.2 |

  The paper claims PriDe is "superior… especially in the low-cost scenario". — [arXiv 2309.03882](https://arxiv.org/abs/2309.03882)
- **Related findings.**
  - Full permutation was not run on 5-option CSQA "due to the extremely high cost".
  - PriDe can be combined with 2–3 random permutations to boost efficiency.
  - The prior transfers across domains, but "there may be a slight degradation in model performance when the domain gap is large".
  - Debiasing flips more wrong→right than right→wrong, mainly on low-confidence items.
  - [arXiv 2309.03882](https://arxiv.org/abs/2309.03882)

### Inferences
- **The team's current setup covers PriDe.** With 5 options, a full cyclic set is 5 orders. Averaging over all cyclic orders already cancels the letter prior, and the stacker's letter-bias term handles what is left globally.
- **Where PriDe can still help:**
  1. Passes run in a **single order** (e.g. Qwen-9B, or Gemma on the easy 70%). Estimate each model's prior from questions where all permutations were run, then divide it out of single-order passes. This is close to free.
  2. **Conditional priors.** Estimate a separate prior for "with hint" vs "no hint" prompts, and for tiled vs whole-image prompts. Bias can differ by prompt format, which the paper notes for domain shifts.
  3. Using **fewer than 5** orders. Combining PriDe with partial permutations is supported by the paper.
- **Expected gain.** Probably small (<0.5 point) given the existing permutation averaging. The paper's big jumps (llama-2-7B +10.8 with cyclic) come from weak base models with strong letter bias, unlike instruction-tuned Gemma/Qwen.

### Gaps
- I found no PriDe evaluation on VLMs or VQA. All results are text-only LLMs, mostly base models from 2023.

---

## 7. VCD (Visual Contrastive Decoding, CVPR 2024) and follow-ups: gains on MCQ and yes/no benchmarks, and the criticisms

### Takeaway
VCD contrasts logits from the real image with logits from a diffusion-noised copy, which costs 2× forward passes. It reported POPE gains of up to +5.8 accuracy and +7.4 F1 on LLaVA-1.5, Qwen-VL and InstructBLIP, but against a *sampling* baseline. A NeurIPS 2025 paper ("The Mirage of Performance Gains") argues the gains come from a crude shift toward "Yes" and from the plausibility constraint turning sampling into near-greedy decoding, not from reduced hallucination. There is no good evidence of gains for letter-probability MCQ scoring, which is already deterministic.

### Cited Findings
- **Method.**
  - p_vcd ∝ softmax[(1+α)·logit(y | v, x) − α·logit(y | v′, x)], where v′ is the image with T diffusion-noise steps.
  - An "adaptive plausibility constraint" keeps only tokens with p ≥ β·max p.
  - Defaults: α = 1, β = 0.1; T = 999 for POPE and 500 for MME and LLaVA-Bench.
  - [Leng et al., arXiv 2311.16922](https://arxiv.org/abs/2311.16922)
- **POPE results (MSCOCO random, accuracy, Regular → VCD):** LLaVA-1.5 83.29 → 87.73; Qwen-VL 84.73 → 88.63; InstructBLIP 80.71 → 84.53. Adversarial: LLaVA-1.5 78.96 → 80.88. "Regular decoding denotes direct sampling". — [arXiv 2311.16922](https://arxiv.org/abs/2311.16922)
- **Criticism ("The Mirage of Performance Gains", NeurIPS 2025).** POPE gains come from two things. The first is "a unidirectional adjustment of the output distribution, which simply biases the model towards producing more 'Yes' outputs". The second is the plausibility constraint, which "accounts for nearly all the performance gains" and "streamline[s] the sampling strategy into an approximation of greedy search". The authors reproduce the gains with simple baselines, such as prompting "Whenever possible, please select Yes". — [Yin et al., arXiv 2504.10020](https://arxiv.org/abs/2504.10020); [NeurIPS 2025 poster](https://nips.cc/virtual/2025/poster/115342) (via search summary)
- **Criticism (CONCOR).** Decoding constraints, generation trajectories and response bias "can confound existing generative and discriminative evaluations" of contrastive decoding (secondary). — [arXiv 2611.30460](https://arxiv.org/abs/2611.30460)

### Inferences
- **Letter scoring is already greedy.** The team takes argmax over letter probabilities, so the plausibility-constraint benefit is already in place. What remains is a prior shift: subtracting the "noised-image" letter distribution. It is close to calibration, and option-order averaging plus the stacker's letter bias already handles the parts that are not image-specific.
- **Cost.** VCD doubles passes for every question. That is one extra full Gemma pass, about the same as everything else on the list, for unproven gain. Not recommended as a decoding rule.
- **Possible cheap use as a stacker feature.** On a subset, log p(letters | image) − p(letters | blank or noised image) as a "visual reliance" feature. This is speculative, and no evidence for MCQ was found.

### Gaps
- No VCD evaluation on letter-scored MCQ benchmarks (e.g. MMBench, SEED) against a greedy baseline was found. The Mirage paper's exact tables were not accessible.

---

## 8. Retrieval-augmented few-shot / in-context examples for VLMs: does showing similar labelled image+QA examples help?

### Takeaway
Evidence is weak to negative for full multimodal in-context examples with VQA. Studies of IDEFICS and OpenFlamingo find multimodal ICL is text-driven. Similarity-retrieved demos behave like a majority vote or answer copying, with recency bias. A benchmark of modern VLLMs finds VQA gains from more shots are mostly answer-style adaptation and nearly vanish under LLM-based scoring.

The positive evidence is for *retrieve candidates, then let the MLLM rank them*:
- RAR: +6.2% average over 11 classification sets at 4-shot.
- IBA: candidate names lift entity identification 25.5% → 40.2%.
- RAVENEA: culture-aware retrieval of documents lifts average cVQA 67.7% → 71.5%.

So the team's current "look-alike Q&A hints" (text) is the evidence-backed form. Adding the neighbours' *images* as extra multimodal context is not well supported and is expensive on T4s.

### Cited Findings
- **IDEFICS-9B and OpenFlamingo.** Multimodal ICL "primarily relies on text-driven mechanisms, showing little to no influence from the image modality". With RICES similarity retrieval it "is not better than a simple strategy based on majority voting over context examples". It "suffer[s] from recency bias, where the model tends to 'copy' the answer of the last example". — [Baldassini et al., arXiv 2404.15736](https://arxiv.org/abs/2404.15736)
- **OpenFlamingo VQA on VQAv2, VizWiz and OK-VQA.** "Similar demonstrations do not always improve results and can sometimes damage them". When a demo has a similar question, the model "often copies the answer from the demonstration… instead of using visual information" (short-cut). Similar-*image* retrieval showed genuine task learning in some cases. — [Li et al., arXiv 2312.01571](https://arxiv.org/abs/2312.01571)
- **VL-ICL Bench.** "Most… models show only limited improvement with ICL" on MathVista, VizWiz and COCO. The improvement is "largely due to the VLLM learning about each dataset's preferred answer style". Re-scoring with LLM-based evaluation "almost eliminates improvement with context size". By contrast, text-only NLP tasks do show real ICL gains. — [Zong et al., arXiv 2403.13164](https://arxiv.org/abs/2403.13164)
- **RAR.** A CLIP retriever over per-category memory returns the top-k (5) candidates, and an MLLM ranks them. +6.2% average improvement at 4-shot over 11 classification datasets; top-1 57.0 → 63.2 at 4-shot and 63.0 → 69.8 at 8-shot (project page, secondary). — [Liu et al., arXiv 2403.13805](https://arxiv.org/abs/2403.13805); [RAR project page](https://liuziyu77.github.io/RAR)
- **IBA.** Giving the MLLM *candidate names* (from image retrieval) instead of open-ended naming lifts identification from 25.5% to 40.2% (E-VQA) and from 45.8% to 73.2% (InfoSeek). — [arXiv 2606.23881](https://arxiv.org/abs/2606.23881)
- **RAVENEA (culture VQA, ICLR 2026).** Retrieving culturally relevant Wikipedia *documents* helps on average (cVQA 67.7 → 71.5 with the CaCLIP retriever). Returns are "marginal or even negative" for the largest models in a family. — [arXiv 2505.14462](https://arxiv.org/abs/2505.14462)

### Inferences
- **Text hints vs image demos.** The team's SigLIP look-alike hints (the Q&A text of neighbours) already capture the mechanism the papers identify, a vote or copy from neighbours. Adding neighbour *images* would add hundreds of visual tokens each per question, which multiplies prefill on a 31B model on T4. The literature suggests the image part adds little.
- **Copying risk in MCQ.** Copying a neighbour's *letter* is meaningless because options differ, while copying its *answer string* helps only if it is the same entity. Hints should therefore present neighbour answers as text, e.g. "a similar photo was of X", rather than letters. They should also be gated by similarity (Section 5), given the recency and copy biases above.
- **Best-supported upgrade.** Convert neighbour answers into an explicit **candidate-entity list** that the model scores (RAR/IBA style). Then feed the chosen entity into text retrieval for the second hop.

### Gaps
- None of the multimodal ICL studies used Gemma-3/4 or Qwen3-class models with letter-probability MCQ scoring, and none tested culture- or landmark-specific VQA with neighbour demos.
- RAR's per-dataset fine-grained numbers were not verified (arXiv blocked).

---

## 9. Cross-cutting: what fits 2×T4 16 GB and the 12 h / 10k-question budget with letter-probability scoring

### Takeaway
Ranked by evidence per unit of compute for this team's error profile (13 identity+hop, 6 detail/text, 5 cultural-knowledge misses out of 25):
1. **Entity-candidate identification plus text reranking (IBA-style)** with bge-reranker-v2-m3. Training-free, shown to beat trained pipelines on E-VQA and InfoSeek, with Bengali reranking gains shown on MIRACL. Adds one short multimodal pass and a small text reranker.
2. **Gating hints** with a stacker that sees both hint and no-hint distributions plus similarity scores. Training-free; the gate is learned on validation.
3. **ViCrop rel-att** with a single-layer hook, on the low-margin subset only. It replaces or augments blind corner tiles.
4. **PriDe-style prior removal** for any single-order passes. Small, near-free.

Not recommended:
- VCD (2× cost, discredited gains).
- ZoomEye, DeepEyes and SEAL at full scale (too many passes, or training required).
- Multimodal few-shot demos (expensive, weak evidence).

### Cited Findings
- **ViCrop overhead.** 1–2 s per question on an A6000 for 7B models (rel-att 1.16 s, LLaVA-1.5). The official Qwen code uses two `output_attentions=True` forward passes. — [arXiv 2502.17422](https://arxiv.org/abs/2502.17422); [qwen2_5_methods.py](https://github.com/saccharomycetes/mllms_know/blob/main/qwen2_5_methods.py)
- **ZoomEye search steps.** About 5–8 per question (LLaVA-OV-7B). — [arXiv 2411.16044](https://arxiv.org/abs/2411.16044)
- **IBA reranker load.** About 4.8k text tokens per question with the BGE reranker vs ~28k for EchoSight's reranker. — [arXiv 2606.23881](https://arxiv.org/abs/2606.23881)
- **bge-reranker-v2-m3 precision.** FP16 inference supported and recommended for speed. — [model card](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- **VCD cost.** Needs a second forward pass with a noised image for every scored token. — [arXiv 2311.16922](https://arxiv.org/abs/2311.16922)
- **PriDe cost.** ×1.15 total cost at α = 5% vs ×4 for cyclic permutation (4-option MMLU). — [arXiv 2309.03882](https://arxiv.org/abs/2309.03882)

### Inferences
- **T4 hardware limits.** T4 (compute capability 7.5) has no native bf16 and no FlashAttention-2. The official ViCrop code loads in bf16, so on T4 it has to run in fp16 and use SDPA or eager attention. Gemma models have historically had fp16 overflow issues in some layers, so validate the fp16 attention extraction on a few examples first. This is a general caution, not verified for Gemma-4.
- **Memory.** Anything that returns all-layer attention maps or needs a backward pass through Gemma-31B will not fit alongside a ~17–20 GB 4-bit 31B model spread over 2×16 GB T4s. Single-layer hooks are the only viable route for Gemma. Qwen3.5-9B leaves more headroom for gradient variants, but they still cost about 2–3× a forward pass.
- **Budget.** ~4.3 s per question total is about one or two Gemma-31B passes over an image prompt on T4s, plus Qwen and overhead. Any per-question addition should therefore be either cheap (text reranker, single-layer attention hook, a short candidate-scoring pass with a reused image KV cache) or applied only to the low-margin subset. The team already uses this subset idea for tiles.
- **Measure before adopting.** For each technique, measure on the validation split: accuracy gain on the targeted error type, and seconds added per question on a T4. Then project to 10k questions. Published gains are on English, high-resolution, or open-ended benchmarks, so none transfers directly.

### Gaps
- No published measurements exist for any of these techniques on Gemma-4 31B or Qwen3.5-9B, on Kaggle T4s, or on Bengali/culture MCQ data. All cost numbers come from A6000-class GPUs or are my estimates.
- The specifics of Gemma-4 31B's architecture (global vs local layers, head counts, image token count) were not verified in this research.
