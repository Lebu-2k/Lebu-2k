# Training-side and data-side options for a fine-tuned VLM on Bangla cultural MCQ VQA

Scope: Kaggle Bangla cultural VQA (5 options A–E, accuracy). The team fine-tunes Qwen3.5-9B with 4-bit LoRA/DoRA and letter-logit CE (~0.73 held-out), and stacks it with Gemma-4 31B (~0.85). Hardware: Kaggle 2×T4 (16 GB each) and an RTX 3080 10 GB.

Access note: arxiv.org, unsloth.ai, proceedings.mlr.press, openaccess.thecvf.com, gorilla.cs.berkeley.edu and moshiiur.github.io could not be reached from this session. Paper full texts were read through Hugging Face's mirrors instead (`huggingface.co/papers/<arXiv id>` and its `.md` rendering of the arXiv HTML), and those are the URLs cited below. Unsloth documentation is cited only from search-engine snippets and is marked as such. Dataset licences were read from the Hugging Face dataset cards and API, and the PEFT merging behaviour from the PEFT 0.22.0 source code.

---

## 1. Model soups and LoRA weight averaging (LoRA soups, TIES/DARE, seed averaging); DoRA caveat

### Takeaway
In the original model-soups paper, a weight average of same-init fine-tunes matched or slightly trailed a logit ensemble on in-distribution accuracy. A uniform soup beat the best single model only when every member was strong. The main benefit of souping is therefore inference cost (one forward pass instead of k), not extra accuracy, so it should not be expected to beat the team's existing seed output-ensemble. Seed-averaging LoRA adapters must average the products ΔW = B·A, not the A and B factors separately. PEFT cannot merge DoRA adapters at all (it raises an error), so mixing DoRA and LoRA requires averaging dense merged weights.

### Cited Findings
**Model soups (Wortsman et al., ICML 2022)**
- Averaging the weights of models fine-tuned from the same pretrained init with different hyperparameters "often improves accuracy and robustness" at no extra inference cost. The resulting ViT-G soup reached 90.94% top-1 on ImageNet (SOTA at the time). — [Model soups, arXiv 2203.05482 (HF mirror)](https://huggingface.co/papers/2203.05482)
- CLIP ViT-B/32 fine-tuned on ImageNet (72-model sweep), ImageNet / avg. distribution-shift accuracy:
  - best individual 80.38 / 47.83
  - uniform soup 79.97 / 51.45
  - greedy soup 81.03 / 50.75
  - learned soup by layer 81.37 / 50.87
  - logit ensemble 81.19 / 50.77
  - greedy ensemble 81.90 / 49.44

  — [Model soups full text (HF mirror)](https://huggingface.co/papers/2203.05482.md)
- "Overall, ensembles achieve higher accuracy on ImageNet while the reverse is true on the distribution shifts." For high learning rates, ensemble performance exceeds soup performance. — [Model soups full text](https://huggingface.co/papers/2203.05482.md)
- The greedy soup improved over the best model in the sweep by 0.7 pp (CLIP) and 0.5 pp (ALIGN). A uniform soup beats the best single model "only when all individual models achieve high accuracy". An "error barrier" between fine-tunes appears mainly with high learning rates. — [Model soups full text](https://huggingface.co/papers/2203.05482.md)
- Appendix G.4 covers seed-only fine-tunes (ViT-B/32, best hyperparameters, k = 1–5 seeds): "The performance of the model soup appears correlated with the performance of the ensemble", and CLIP-pretrained models are "more amenable to both ensembling and souping". — [Model soups full text](https://huggingface.co/papers/2203.05482.md)
- Model Stock (2024) reports that a layer-wise average of only two fine-tuned models, pulled toward the pretrained "center", surpasses Model Soup on CLIP. — [Model Stock, arXiv 2403.19522 (HF)](https://huggingface.co/papers/2403.19522)

**LoRA-specific**
- LoRA ensembles (Wang et al., 2023) train the same LoRA M times with different random inits and average the predictions (p_ens = 1/M Σ p). With M = 5 components on multiple-choice QA (commonsense and MMLU subsets), they "improve accuracy and calibration over naive LoRA fine-tuning". MC dropout gave only "a marginal improvement" by comparison. — [LoRA ensembles, arXiv 2310.00035 (HF mirror)](https://huggingface.co/papers/2310.00035.md)
- LoRA Soups (Prabhakar et al., COLING 2025 Industry) merges LoRAs trained on different skills. Their CAT method (learnable layer-wise weighted concatenation) beats existing merging methods by an average of 43% and data mixing by 12% on math-word problems. The paper covers only binary (2-skill) composition. — [LoRA Soups, arXiv 2410.13025 (HF)](https://huggingface.co/papers/2410.13025); [ACL Anthology](https://aclanthology.org/2025.coling-industry.55)
- In LoRA Soups, the TIES and DARE baselines were applied to the LoRA factors (A_k, B_k). The authors note that prior work reports TIES and DARE "are worse than DATA [mixing] in the multitask setting", and that this also held in their skill-composition setting. — [LoRA Soups full text (HF mirror)](https://huggingface.co/papers/2410.13025.md)
- TIES-Merging trims small deltas, elects a sign per parameter and averages only the agreeing values. It was designed to fix interference between different-task models. — [TIES, arXiv 2306.01708 (HF)](https://huggingface.co/papers/2306.01708)
- DARE: SFT delta parameters are typically within ±0.005, and up to 99% can be dropped and rescaled without loss. Merging WizardLM with WizardMath raised GSM8K from 2.2 to 66.3, also a different-task setting. — [DARE, arXiv 2311.03099 (HF)](https://huggingface.co/papers/2311.03099)
- SeedLoRA (ICML 2025) studies LoRAs trained on the same task with different seeds. It reports that they "develop unique strengths" and proposes a two-stage fusion. I could see only the search snippet, so no accuracy numbers are available. — [SeedLoRA, ICML 2025 poster](https://icml.cc/virtual/2025/poster/46328)
- A 2026 study found that adaptive merging methods fail to produce meaningful and consistent improvements over training a new target-task LoRA. This is about cross-task merging and was seen only as a search snippet. — [The Appeal and Reality of Recycling LoRAs with Adaptive Merging, arXiv 2602.12323](https://arxiv.org/html/2602.12323v1)
- AdapterSoup averaged same-domain adapters trained with different hyperparameters; soups of small-learning-rate (5e-4) adapters were best in-domain (search snippet). — [AdapterSoup, arXiv 2302.07027](https://arxiv.org/pdf/2302.07027)

**PEFT implementation facts (peft 0.22.0 source, `peft/tuners/lora/model.py`)**
- `add_weighted_adapter` raises `ValueError("add_weighted_adapter does not support DoRA (problematic adapter ...)")`. It also rejects adapters that use `target_parameters` (needed, for example, for fused MoE expert weights) and KaSA. — [PEFT model.py (pip wheel)](https://pypi.org/project/peft/)
- The `linear`, `ties`, `dare_linear`, `dare_ties` and `magnitude_prune` types require all adapters to have the same rank and combine the A and B matrices separately. `cat` concatenates the A's (each scaled by weight × scaling) and the B's, so the new rank is the sum of the ranks and the result exactly equals Σ wᵢ·Bᵢ·Aᵢ. The `svd*` types compute an SVD of the merged ΔW to a target rank. — [PEFT model.py (pip wheel)](https://pypi.org/project/peft/); [PEFT model-merging guide](https://huggingface.co/docs/peft/main/en/developer_guides/model_merging)
- The PEFT guide shows TIES/DARE merging through `combination_type="ties"` / `"dare_ties"` with a `density` value. It notes that special-token issues do not arise "if you're only merging LoRA adapters trained from the same base model". — [PEFT model-merging guide](https://huggingface.co/docs/peft/main/en/developer_guides/model_merging)

### Inferences
- **The averaging method matters.** In standard LoRA, A starts random (seed-dependent) and B starts at zero. Averaging A and B separately across seeds (PEFT `linear`) gives mean(B)·mean(A), which differs from mean(BᵢAᵢ). The cross terms Bᵢ·Aⱼ are effectively noise, so this is not a model soup. A true uniform soup of LoRA fine-tunes is W₀ + (1/k)ΣBᵢAᵢ, which PEFT's `cat` with weights 1/k gives exactly (rank k·r, small extra cost). Alternatively, run `merge_and_unload` per adapter into dense weights and average those.
- **Expected gain vs output ensembling.** For a test set drawn from the same distribution as train (likely here), Wortsman's numbers say a uniform soup is at most about equal to a logit ensemble of the same members, and can fall below the best single member. A greedy soup, which adds members only while held-out accuracy improves, is the safe recipe. Because the team already ensembles seeds at the output level, replacing that with a soup should be roughly accuracy-neutral or slightly negative. The payoff is inference time: one 9B forward pass instead of k, which frees time for options-permutation test-time augmentation or a bigger model in the stack.
- **Cheapest test.** Load 3–5 seed LoRAs of the same rank and targets. Build a `cat` adapter with weights 1/k, score the 300-item held-out split, and compare against the logit average of the same seeds. Greedy-add seeds in order of held-out accuracy.
- **TIES/DARE for same-task seeds.** These methods target sign conflicts between different tasks. Same-task seed deltas should mostly agree in sign, so there is little reason to expect a gain over plain ΔW averaging, and no source tests TIES/DARE on same-task seed LoRAs.
- **DoRA caveat.** DoRA computes W' = m ⊙ (W₀ + BA) / ‖W₀ + BA‖ (column-wise), which is nonlinear in BA. Averaging the m's and BA's separately is only an approximation, and PEFT refuses it. To combine DoRA with LoRA adapters, or DoRA with DoRA:
  1. Dequantize the 4-bit base to fp16.
  2. `merge_and_unload` each adapter into its own dense copy, or stream layer by layer to save RAM. A 9B model in fp16 is about 18 GB per copy.
  3. Average the dense weights.
  4. Re-quantize to 4-bit.

  Re-quantization adds NF4 rounding error that the adapters never saw in training, so re-validate after merging. Otherwise keep DoRA and LoRA members in the output ensemble.

### Gaps
- No published numbers were found for weight-averaging same-task LoRA seeds versus logit-ensembling them on an LLM or VLM MCQ task. SeedLoRA's tables were not reachable (proceedings.mlr.press was blocked).
- No source tests soups of QLoRA adapters on a 4-bit base specifically, or DoRA soups.

---

## 2. RL with verifiable rewards (GRPO) for VLMs on MCQ: gains over SFT, compute, feasibility on T4/3080

### Takeaway
GRPO-style RL beats SFT in few-shot and out-of-domain settings: +24.3 points one-shot on fine-grained classification where SFT dropped 4.3, and 63.16 vs 54.82 out-of-domain on grounding. For perception or classification-like tasks, "No-Thinking" RL (answer only, exact-match reward) matches or beats RL with chain-of-thought at much lower cost. The team trains on ~3k+ items with a direct letter-CE objective, so it is not in the few-shot regime where the gaps are largest, and the expected gain is uncertain. GRPO on a 9B in 4-bit is plausible on one T4 only in the short "no-thinking" form. RL on a 26–31B model is impractical on this hardware.

### Cited Findings
**Visual-RFT (ICCV 2025)**
- Fine-tuned Qwen2-VL 2B/7B with GRPO and rule-based rewards. For classification the reward is R_cls = R_acc + R_format. — [Visual-RFT, arXiv 2503.01785 (HF mirror)](https://huggingface.co/papers/2503.01785.md)
- One-shot fine-grained classification with about 100 samples (Flower102, Pets37, FGVC-Aircraft, Cars196): +24.3% over baseline, while SFT showed "a noticeable decline (−4.3%)". — [Visual-RFT full text](https://huggingface.co/papers/2503.01785.md)
- Few-shot detection: +21.9 over baseline on COCO 2-shot and +15.4 on LVIS (arXiv v1). The ICCV version reportedly cites 21.0 on COCO 4-shot (search snippet), so the exact numbers depend on the version. — [Visual-RFT abstract (HF)](https://huggingface.co/papers/2503.01785); [ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_Visual-RFT_Visual_Reinforcement_Fine-Tuning_ICCV_2025_paper.pdf)
- Reasoning grounding (LISA) was trained on 239 images, 500 steps for both SFT and RFT. — [Visual-RFT full text](https://huggingface.co/papers/2503.01785.md)

**CLS-RL / "To Think or Not To Think" (arXiv 2503.16188)**
- In few-shot MLLM classification fine-tuning, "SFT can cause severe overfitting issues and may even degrade performance over the zero-shot approach". Rule-based RL (CLS-RL) outperforms SFT on most datasets, and a cross-dataset "free-lunch" gain appears. — [CLS-RL abstract (HF)](https://huggingface.co/papers/2503.16188)
- No-Thinking-RFT uses the prompt "{Question} Please directly output the answer", drops the format reward and uses only an equality accuracy reward. It "outperforms Thinking-RFT in 10 out of 11 datasets" (4-shot). Thinking-RFT "requires significantly more time for both training and inference" than SFT and No-Thinking-RFT. — [full text (HF mirror)](https://huggingface.co/papers/2503.16188.md)
- Further findings: "Visual perception tasks do not require thinking during RFT". Smaller models (2B) produce trivial CoT, and answers inside the thinking tags and the answer tags are sometimes inconsistent. — [full text](https://huggingface.co/papers/2503.16188.md)
- Setup: Qwen2-VL-2B full-parameter training on 8×A100, batch size 1 per GPU with grad-accum 2, images resized to 328×328. It follows the R1-V and VLM-R1 codebases. — [full text](https://huggingface.co/papers/2503.16188.md)

**Other VLM RL results**
- "On the Suitability of RFT to Visual Tasks": RFT is "generally better than SFT on visual tasks", but more thinking helps complicated tasks and "harm[s]" simple ones. — [arXiv 2504.05682 (HF)](https://huggingface.co/papers/2504.05682)
- VLM-R1 (3B): out-of-domain LISA-Grounding 63.16 for RL vs 54.82 for SFT. COCO detection 21.1 vs 17.8 AP, and OVDEval 31.01 vs 26.50 nms-AP. The paper also reports reward hacking in detection. — [VLM-R1, arXiv 2504.07615 (HF)](https://huggingface.co/papers/2504.07615); figures from [search summary of the arXiv HTML](https://arxiv.org/html/2504.07615v2)
- Vision-R1 (7B) is heavy: a 200K multimodal CoT cold-start set, then GRPO on 10K math items. It reports about +6% average on math benchmarks and 73.5% on MathVista. — [Vision-R1, arXiv 2503.06749 (HF)](https://huggingface.co/papers/2503.06749)
- "SFT or RL?" (VLAA-Thinker): SFT on distilled reasoning traces "can significantly undermine subsequent RL" through "pseudo reasoning paths". — [arXiv 2504.11468 (HF)](https://huggingface.co/papers/2504.11468)
- ACRE (2025) tested GRPO on multiple-choice VQA. Standard GRPO gave only 79.7% consistency between reasoning and chosen answer on MMVU. Adding a reward that re-asks the question with shuffled options and requires the same correct answer improved results by +2.2% (video reasoning) and +1.5% (math) over GRPO. — [ACRE, arXiv 2510.10104 (HF)](https://huggingface.co/papers/2510.10104)

**Tooling (Unsloth; site blocked, from search snippets)**
- Unsloth says Qwen2.5-VL-7B can be trained with GRPO on a free Colab T4. It ships Qwen2.5-VL Vision GRPO and GSPO notebooks, and its docs now feature Qwen3-VL. — [Unsloth vision RL blog](https://unsloth.ai/blog/vision-rl); [Unsloth VLM RL docs](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/vision-reinforcement-learning-vlm-rl)
- Unsloth's vLLM fast-inference path does not support LoRA on vision layers (`finetune_vision_layers=False`). The example uses `max_seq_length = 16384` "to fit image in context". The docs also mention a Qwen2.5-VL RL quirk where outputs contain stray "addCriterion" text. — [Unsloth VLM RL docs](https://unsloth.ai/docs/new/vision-reinforcement-learning-vlm-rl)

### Inferences
- **A single-letter GRPO behaves much like the team's current loss.** The team's letter-logit CE already directly optimizes the probability of the correct letter. With a single-letter answer (No-Thinking GRPO), the policy gradient is a reweighted version of the same signal: it concentrates on items where the model is uncertain and only uses sampled letters. The upside is regularisation and less overfitting, the mechanism CLS-RL credits, rather than new knowledge.
- **Where the big gains came from.** They came in the 1–16-shot regime where SFT overfits. With 3k competition items plus 7–14k extra, the team's regime is closer to "data-rich", where Visual-RFT says SFT "slightly exceeds the baseline" but still trails RFT. Treat the likely gain as roughly 0–2 points (a guess) and validate on the held-out split before investing.
- **Most promising low-cost RL variant.** Start from the current SFT LoRA. Run No-Thinking GRPO with a reward of 1 for the exact correct letter, about 4–8 sampled answers per item, and options shuffled per rollout, ACRE-style, to fight position bias. Option-shuffling is also usable as SFT augmentation and as inference-time averaging without any RL.
- **Thinking-GRPO cost on T4.** With CoT, each step needs G rollouts of hundreds of tokens with image tokens. A 9B 4-bit model decodes slowly on a T4 (fp16 only, no bf16). Unsloth's claim covers 7B on one T4, so 9B is borderline, and the 3080's 10 GB is too small for a 9B with long rollouts.
- **26–31B RL.** A 31B in 4-bit does not fit on a single 16 GB T4 (see Q4), and RL multiplies the generation cost. This is not practical on this hardware.
- **Ordering risk.** Per "SFT or RL?", SFT on distilled CoT before RL can hurt. If the team ever adds thinking-RL, the Gemma-26B distillation targets should not be long CoT traces.

### Gaps
- No published study applies GRPO to culturally grounded multilingual MCQ VQA, or to Qwen3.5 specifically.
- No measured T4 throughput or VRAM figures were found for vision-GRPO on a 9B model. Unsloth's page with exact numbers was unreachable.
- R1-V's own results were not retrieved; it appears here only as the codebase CLS-RL builds on.

---

## 3. Extra Bangla / South Asian cultural VQA datasets: sizes, licences, training permission, overlap risk

### Takeaway
The most relevant extra sources are BanglaProtha and BanglaVerse. BanglaProtha (WACV 2026) is native-Bengali MCQ about Bangladeshi culture, but no licence is stated anywhere. BanglaVerse is Apache-2.0 MCQ but has only 1,152 images, and the team already uses it. ChitroJera (about 15.3k, open-ended) has an MIT-licensed repo, but the dataset card gives no licence. CVQA is a test set with per-image licences, part of them non-commercial or research-only, and its Bengali subset is India-region. Bangla-Bayanno is CC BY 4.0 but is translated COCO/VQA v2 with no cultural content. Every Bangladesh-culture source carries a real risk of near-duplicate images with the competition, so image-level dedup is mandatory.

### Cited Findings
**ChitroJera (ECML PKDD 2025)**
- Described as "over 15k samples" from "locally relevant data sources". The HF copy `pltops/chitroJera` has 12,231 train, 1,529 valid and 1,532 test rows (15,292 total), with fields image_name, Captions, Question, Answer and Category. — [arXiv 2410.14991 (search)](https://arxiv.org/abs/2410.14991v1); [HF pltops/chitroJera card](https://huggingface.co/datasets/pltops/chitroJera)
- The GitHub repo `farhanishmam/ChitroJera` is MIT-licensed (sidebar and LICENSE file), and the README has no separate data-licence section. The data is distributed via Kaggle (`sourove/chitrojera`). — [GitHub ChitroJera](https://github.com/farhanishmam/ChitroJera)
- Image sources are the BanglaLekhaCaptions, Bornon and BNature datasets. Answers are short and free-form (average 1.43 words, range 1–8), not MCQ. — [GitHub ChitroJera](https://github.com/farhanishmam/ChitroJera)
- The HF card for `pltops/chitroJera` has no licence field. A third-party eval subset card notes that "their dataset card gives no licence, so check the authors' terms before you use it". — [HF ehzawad/chitrojera-bn-vqa-eval500](https://huggingface.co/datasets/ehzawad/chitrojera-bn-vqa-eval500)

**CVQA (NeurIPS 2024)**
- 9k questions, 28 countries, 26 languages and 11 scripts in v1. Later versions report about 10k samples over 30 countries and 31 languages. The HF card says "39 country-language pairs" and has a single `test` split of about 10.4k rows. — [CVQA abstract (HF)](https://huggingface.co/papers/2406.05967); [HF afaji/cvqa card](https://huggingface.co/datasets/afaji/cvqa)
- Licence wording, verbatim from the card:
  - "This data is designed for use as a test set."
  - "Note that each question has its own license. All data here is free to use for research purposes, but not every entry is permissible for commercial use."
  - `Image Source` takes the values "Self-open" or "Self-research_only".

  Per-row licences seen include CC BY-SA, CC BY-NC, CC0, GFDL, Public domain and the Unsplash License. The card has no explicit "do not train on this" sentence. — [HF afaji/cvqa README](https://huggingface.co/datasets/afaji/cvqa/raw/main/README.md)
- A `('Bengali', 'India')` subset exists (rows seen on the card). The BanglaProtha authors state that CVQA "simplifies the Bengali culture to the Indian region only, overlooking ... Bengali culture from Bangladesh" (search snippet of the WACV paper). — [HF afaji/cvqa](https://huggingface.co/datasets/afaji/cvqa); [BanglaProtha WACV 2026](https://openaccess.thecvf.com/content/WACV2026/html/Fahim_BanglaProtha_Evaluating_Vision_Language_Models_in_Underrepresented_Long-tail_Cultural_Contexts_WACV_2026_paper.html)

**Bangla-Bayanno (arXiv 2508.19887)**
- 52,650 QA pairs over 4,750+ COCO images, built from VQA v2 and translated with LLM-assisted refinement. It splits into polar 19,619, numeric 6,484 and descriptive 26,033, all open-ended. — [HF paper page](https://huggingface.co/papers/2508.19887)
- Licence field: "cc-by-4.0". The card says the dataset "is released under CC BY 4.0" and "Attribution required". — [HF Remian9080/Bangla-Bayanno](https://huggingface.co/datasets/Remian9080/Bangla-Bayanno)

**BanglaVerse (arXiv 2603.21165, 2026)**
- HF card licence: `apache-2.0`. It has 1,152 manually curated images in nine domains: Culture, Food, History, Media & Movies, National Achievements, Nature, Personalities, Politics and Sports. In total there are 20,727 VQA pairs and 10,377 captions (32,256 artifacts) across 9 splits (Bangla, English, Hindi, Urdu and five dialects), each with 1,152 rows. Fields include `options`, `original_options` and `answer`, so the data is MCQ-style. — [HF FaiyazAbdullah114708/BanglaVerse](https://huggingface.co/datasets/FaiyazAbdullah114708/BanglaVerse)
- The paper's key finding is that "the main bottleneck is missing cultural knowledge rather than visual grounding alone". — [BanglaVerse abstract (HF)](https://huggingface.co/papers/2603.21165)

**BanglaProtha (WACV 2026)**
- A Bengali-culture VQA set with questions in native Bengali and "semantically similar multiple-choice options", covering nine cultural aspects. The data is on Kaggle (`sourove/banglaprotha`) and the code on GitHub `farhanishmam/BanglaProtha`. — [WACV 2026 page (search)](https://openaccess.thecvf.com/content/WACV2026/html/Fahim_BanglaProtha_Evaluating_Vision_Language_Models_in_Underrepresented_Long-tail_Cultural_Contexts_WACV_2026_paper.html); [GitHub BanglaProtha](https://github.com/farhanishmam/BanglaProtha)
- The GitHub repo has no LICENSE file and states no licence. The HF copy `pltops/banglaprotha` has 6,502 train rows (fields Figure_path, Question, Answer) and no licence field. BanglaVerse's paper lists BanglaProtha at 8,034 items (secondary figure, unverified). — [GitHub BanglaProtha](https://github.com/farhanishmam/BanglaProtha); [HF pltops/banglaprotha (API)](https://huggingface.co/datasets/pltops/banglaprotha)

**IndicVisionBench (2025)**
- About 5K images and 37K+ QA pairs over 13 culturally grounded topics, in English and 10 Indian languages, covering OCR, MMT and VQA. The HF copy `lalit-03/IndicVisionBench` is tagged `cc-by-4.0`. — [arXiv 2511.04727 (HF)](https://huggingface.co/papers/2511.04727); [HF datasets API](https://huggingface.co/api/datasets?search=IndicVisionBench)

**Not found**
- No dataset named "BangladeshiVQA" turned up in web search or the HF datasets API. No "BLUCK" entry turned up in HF paper search. — [HF datasets API search](https://huggingface.co/api/datasets?search=Bangladeshi)

### Inferences
- **Training permission.**
  - Bangla-Bayanno (CC BY 4.0) and BanglaVerse (Apache-2.0) are cleanly licensed for training, given attribution.
  - ChitroJera's repo is MIT, but the data has no explicit licence on its card. Document the MIT repo licence and the Kaggle dataset licence field, which I could not check.
  - BanglaProtha has no stated licence anywhere I could see. Under strict "licensed and documented" rules it is risky unless the Kaggle page shows one.
  - CVQA is explicitly a test set with research-only and NC rows. Training on it conflicts with its intended use and possibly with Kaggle's commercial-use or winner-licence terms. Its Bengali portion is India-centric anyway, so the benefit is small.
- **Overlap and leakage risk is highest for BanglaProtha, BanglaVerse and ChitroJera.** All three are web-curated Bangladeshi cultural images (landmarks, festivals, food, personalities) of the same kind as the competition's. If the competition was itself built from one of these sources, training on it is test leakage.
  - Before use, run near-duplicate detection between every external image and the competition train and test images: perceptual hash plus CLIP/SigLIP cosine similarity with a manually reviewed threshold. Drop matches and log the counts.
  - Also dedup questions by text similarity, since some competitions paraphrase public QA.
- **Format conversion.** ChitroJera and Bangla-Bayanno are open-ended and need 4 generated distractors to match the 5-option format. BanglaProtha and BanglaVerse are already MCQ (option count unverified) and need padding or trimming to 5 options.
- **Expected value.** Given BanglaVerse's finding that missing cultural knowledge is the bottleneck, BanglaProtha's Bangladesh-specific named-entity content is the most promising addition. Bangla-Bayanno (COCO) adds Bangla language practice but no cultural knowledge, and likely adds little to accuracy on cultural questions.
- **Third-party HF mirrors.** The `pltops` account hosts mirrors of ChitroJera and BanglaProtha, plus a `gemma-cvqa-v4_pred` repo. Cite the original authors and sources, not the mirrors, in competition documentation.

### Gaps
- Size of the CVQA Bengali subset: the statistics are in an image, and datasets-server was unreachable.
- BanglaProtha's exact size, option count, image sources and licence: the paper PDF and moshiiur.github.io were unreachable.
- The Kaggle licence fields for `sourove/chitrojera` and `sourove/banglaprotha` were not checked.
- Whether IndicVisionBench includes Bengali, and its Bangladesh coverage, were not verified.
- The image sources of BanglaVerse's 1,152 images were not found.
- BLUCK was not found. My searches produced no evidence of a Bangla multimodal cultural benchmark under that name.

---

## 4. QLoRA fine-tuning of Gemma-4 26B-A4B / 31B on 2×T4

### Takeaway
Unsloth states that Gemma-4 31B QLoRA needs about 22 GB, so it does not fit on one 16 GB T4. It would need the layers split across both T4s (naive pipeline, one GPU active at a time) with gradient checkpointing and short sequences. Its fp16-only path on T4 also has documented overflow issues for 31B and 26B-A4B. The 26B-A4B MoE does far less compute per token (3.8B active), but fused expert weights complicate LoRA and merging. Feasible in principle; slow and fragile in practice.

### Cited Findings
- Gemma-4 31B has 30.7B total parameters and a ~550M vision encoder. Gemma-4 26B-A4B has 25.2B total and 3.8B active parameters, "8 active / 128 total and 1 shared" experts, and a ~550M vision encoder. The licence is Apache 2.0. — [HF google/gemma-4-31B-it card](https://huggingface.co/google/gemma-4-31B-it); [HF unsloth/gemma-4-26B-A4B-it card](https://huggingface.co/unsloth/gemma-4-26B-A4B-it)
- Unsloth docs (search snippets of the German and Chinese pages): "31B QLoRA funktioniert mit 22 GB" ("31B QLoRA works with 22 GB"). 26B-A4B LoRA needs ">40 GB". The larger Gemma 4 notebooks "benötigen A100" ("need an A100"). Unsloth claims about 60% less VRAM than FA2 setups. — [Unsloth Gemma 4 training guide](https://unsloth.ai/docs/models/gemma-4/train); [German version](https://unsloth.ai/docs/de/modelle/gemma-4/train)
- A secondary report of Google's guide gives about 21 GB for 26B-A4B QLoRA and about 160 GB for full fine-tuning. This conflicts with Unsloth's ">40 GB", which is probably 16-bit LoRA rather than QLoRA. — [pasqualepillitteri.it summary](https://pasqualepillitteri.it/en/news/37639/gemma-4-fine-tuning-vram-google-guide)
- T4 fp16 caveat (Unsloth, search snippet): an attention mask value of −1e9 overflows the fp16 maximum of 65504, which "breaks 31B and 26B-A4B inference on T4s unless patched". — [Unsloth Gemma 4 guide (snippet)](https://unsloth.ai/docs/models/gemma-4/train)
- Unsloth issue #5154: Gemma-4 31B QLoRA hit OOM on an RTX 5090 (32 GB) even at seq_length 512 and LoRA r=8 with PyPI `unsloth==2026.4.4`, because of a generic SDPA path.
  - Gemma 4 uses hybrid attention: 50 sliding-window layers with head_dim 256 and 10 global layers with head_dim 512. FlashAttention-2 rejects head_dim above 256, so SDPA is used, at a memory cost.
  - The issue was closed on 2026-04-26 after the Unsloth Studio build ran at about 22 GB (stack: transformers 5.5.3, trl 0.23.1, bitsandbytes 0.49.2).

  — [GitHub unslothai/unsloth#5154](https://github.com/unslothai/unsloth/issues/5154)
- One guide suggests a learning rate of 1e-4 for 31B and the `unsloth/gemma-4-31B-it-bnb-4bit` pre-quantized base. — [botmonster guide (search snippet)](https://botmonster.com/ai/gemma-4-fine-tuning-unsloth-domain-specific-single-gpu/)
- PEFT's `add_weighted_adapter` rejects adapters that target raw `nn.Parameter`s (`target_parameters`), which is how fused MoE expert weights are usually adapted. — [PEFT 0.22.0 source](https://pypi.org/project/peft/)

### Inferences
- **Memory budget (back-of-envelope).** NF4 weights take about 0.5–0.56 bytes per parameter, so 31B needs about 16–17.5 GB for weights alone. That exceeds a single T4, so a `device_map` split across the two T4s (about 32 GB total) is mandatory, leaving roughly 12–14 GB for LoRA weights, optimizer state, activations and image tokens. This is consistent with Unsloth's 22 GB single-GPU figure. Unsloth's multi-GPU support is limited, so plain HF + PEFT + bitsandbytes with `device_map="auto"` and gradient checkpointing is the likely route. Expect batch size 1, short sequences, and LoRA only on the language-model attention and MLP.
- **Time (rough).** Training costs about 6–8 × N × tokens FLOPs. For 31B on 3k items × about 600 tokens (1.8M tokens), that is roughly 3–4.5e17 FLOPs per epoch. In a naive 2-GPU pipeline only one T4 works at a time. At an assumed 5–15 effective TFLOPS (T4 peak fp16 tensor throughput is about 65, and 4-bit dequantization lowers utilisation), one epoch takes very roughly 6–25 hours. That is a large share of the 30 h/week quota per epoch, before adding the 7–14k extra items. Measure step time on 50 items before committing.
- **26B-A4B.** Compute per token is about 8× lower (3.8B active), but all expert weights must be resident (about 14 GB in 4-bit), and LoRA on fused experts may not be supported by the standard tooling. LoRA on attention plus the shared expert only is the safer subset, but that is untested here.
- **fp16 risk.** T4 has no bf16, so the documented −1e9 mask overflow and general fp16 activation-overflow risks apply. Use a patched Unsloth or transformers version and check for NaN losses early.
- **RTX 3080 (10 GB)** cannot hold either Gemma-4 large model for training.

### Gaps
- No first-hand report was found of Gemma-4 31B or 26B-A4B QLoRA actually running on 2×T4, nor any measured T4 step times.
- The image token count per image for Gemma 4 (which drives sequence length) was not retrieved.
- Whether PEFT/bitsandbytes LoRA supports Gemma-4 26B-A4B's expert layers in 4-bit was not verified.

---

## 5. Training with retrieved context (RAFT, RA-DIT): does RAG-aware fine-tuning beat inference-only RAG?

### Takeaway
Yes, for text QA. RAFT (LLaMA2-7B) trained with the gold document plus distractors, and with the gold document removed for part of the data. It beat both domain-specific fine-tuning with RAG and base model + RAG on all five benchmarks, sometimes by very large margins. RA-DIT gained up to +8.9% zero-shot over in-context RAG. No multimodal VQA evidence was found, so applying this to image-retrieval context in the competition is an inference.

### Cited Findings
- **RAFT recipe.** Each training example has a question, a document set and a chain-of-thought answer that quotes the relevant document. A fraction P of examples includes the gold ("oracle") document plus distractors; the rest contain only distractors. — [RAFT, arXiv 2403.10131 (HF mirror)](https://huggingface.co/papers/2403.10131.md)
- RAFT Table 1 (LLaMA2-7B), scores for PubMed / HotpotQA / HuggingFace / Torch Hub / TensorFlow Hub:

  | Method | PubMed | HotpotQA | HuggingFace | Torch Hub | TF Hub |
  |---|---|---|---|---|---|
  | LLaMA2-7B + RAG | 58.8 | 0.03 | 26.43 | 8.60 | 43.06 |
  | Domain fine-tune (DSF) | 59.7 | 6.38 | 61.06 | 84.94 | 86.56 |
  | DSF + RAG | 71.6 | 4.41 | 42.59 | 82.80 | 60.29 |
  | GPT-3.5 + RAG | 71.60 | 41.5 | 29.08 | 60.21 | 65.59 |
  | RAFT | 73.30 | 35.28 | 74.00 | 84.95 | 86.86 |

  — [RAFT full text](https://huggingface.co/papers/2403.10131.md)
- Adding RAG to a domain-fine-tuned model "doesn't invariably" help: DSF + RAG is worse than DSF on HuggingFace (42.59 vs 61.06) and TensorFlow Hub (60.29 vs 86.56). — [RAFT full text](https://huggingface.co/papers/2403.10131.md)
- **CoT ablation.** RAFT without CoT scored 68.30 / 25.62 / 59.07 / 86.56 / 83.21, so CoT added 9.66 points on HotpotQA and 14.93 on HuggingFace. It slightly hurt on Torch Hub (84.95 vs 86.56). — [RAFT full text](https://huggingface.co/papers/2403.10131.md)
- **Gold-document fraction.** "the optimal proportion varies across datasets, with P% ranging from 40%, 60%, and 100%". Training used 4 distractors plus the gold document. — [RAFT full text](https://huggingface.co/papers/2403.10131.md)
- **Distractors.** Fine-tuning with only the gold document "frequently results in inferior performance" compared with including distractors. Training with distractors made the model "more resilient to fluctuations in the number of documents encountered during testing". The best number of training documents was 4 for NQ, 3 for TriviaQA and 2 for HotpotQA. — [RAFT full text](https://huggingface.co/papers/2403.10131.md)
- **RA-DIT** fine-tunes in two stages: (1) the LM learns to use retrieved passages, and (2) the retriever is tuned toward the LM's preferences. Each stage helps and both together help more. RA-DIT 65B beats in-context RALM by up to +8.9% (0-shot) and +1.4% (5-shot) on average across knowledge-intensive benchmarks. — [RA-DIT, arXiv 2310.01352 (HF)](https://huggingface.co/papers/2310.01352)

### Inferences
- **What RAG means here.** The analogue of retrieved documents is retrieved context for each test image. Examples are the labels or questions and answers of the k most similar training or external images (SigLIP/CLIP kNN), captions, or short Wikipedia/Banglapedia text about recognised entities. Per RAFT, the 9B should then be fine-tuned with that context present, not just given it at inference.
- **Recipe.**
  - Include the genuinely relevant neighbour in about 40–80% of training items. Always add 2–4 distractor neighbours, and train some items with distractors only, so the model learns to ignore unhelpful context.
  - Use text-only context (neighbour Q/A or captions) rather than extra images to keep T4 sequence lengths manageable.
  - The team uses letter-logit CE without CoT. RAFT's CoT gains may not transfer, but the distractor and P% findings are independent of CoT.
- **Critical leakage and mismatch control.**
  - When building retrieval context for training items, exclude the item itself and its near-duplicates (leave-one-out), and any image from the same source cluster. Otherwise the model learns to copy the neighbour's answer, which cannot happen at test time.
  - The retrieval index used at test time must not contain near-copies of test images from external data. That would be leakage under the competition rules.
- **Cost.** One extra LoRA run with longer prompts, at about 1.3–2× the SFT time depending on context length. Inference cost rises in proportion to prompt length.

### Gaps
- No published evidence was found of RAFT-style retrieval-aware fine-tuning for VQA or VLMs, or for MCQ formats. All cited results are text QA.
- No source compares context fine-tuning against inference-only context for culturally grounded image QA.
- RAFT's Figure 5 and 6 curves (exact P% vs accuracy) are images and were not extracted.
