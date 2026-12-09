# Would a model-as-a-judge / verifier step beat probability-level stacking for 5-option Bangla cultural VQA?

*Access note: arxiv.org could not be reached from this session (DNS blocked by the network policy), so paper contents were read through the huggingface.co/papers mirror of the same arXiv IDs. Citations below point to the canonical arXiv/conference URL. Where a venue is from my recollection and not confirmed by a page I read, it is flagged "(venue unconfirmed)". Project numbers come from the team's own docs in this repo (`docs/onneshon_methods_explained.tex`, `docs/project_explained.tex`, `gemma31b_cascade_submit.py`).*

## Q1. How accurate are LLM/VLM judges, what biases do they have, and do they reliably pick the right answer when they are not stronger than the candidates?

### Takeaway
Judges do about as well as the same model does when it answers the question itself, and they add biases of their own (position/letter order, length, self-preference). Open VLMs used as judges are near or below chance on hard multimodal pairs. A judge helps reliably only when it is clearly stronger than the candidates or has information they lack (e.g. a reference answer). Neither holds when Gemma-4 31B judges an ensemble it already dominates.

### Cited Findings
**Text LLM judges (Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", arXiv 2306.05685; NeurIPS 2023 Datasets & Benchmarks, venue unconfirmed in the page I read):**
- On MT-bench (non-tie votes), GPT-4 agreed with human experts 85% of the time, against 81% human–human agreement. — [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)
- Position bias: when the two answers are swapped, the judge gives the same verdict only 65.0% of the time for GPT-4 (77.5% with few-shot examples), 46.2% for GPT-3.5 and 23.8% for Claude-v1. GPT-4 favoured the first position in 30.0% of cases. — [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)
- Verbosity bias ("repetitive list" attack): failure rate 91.3% for Claude-v1 and GPT-3.5, 8.7% for GPT-4. — [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)
- Self-enhancement: GPT-4 gave its own answers about a 10% higher win rate, Claude-v1 about 25%. The authors say the data are too limited to confirm the bias. — [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)
- Limited ability to grade math/reasoning: GPT-4 misjudged 14/20 math questions with the default prompt, 6/20 with chain-of-thought and 3/20 when given a reference answer. — [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)

**Judging is about as hard as solving (Tan et al., "JudgeBench", arXiv 2410.12784; ICLR 2025, venue unconfirmed):**
- On hard pairs where one response is objectively correct (knowledge, reasoning, math, coding; random = 50%): GPT-4o scored 50.86% with a vanilla prompt and 56.57% with the Arena-Hard prompt; Claude-3.5-Sonnet 64.29%; Llama-3.1-405B 56.86%. Fine-tuned judges did worse: Skywork-Critic-70B 57.43%, Prometheus2-7B 34.86%, Prometheus2-8x7B 40.29%. The best reward models reached about 64% (Skywork-Reward-Gemma-2-27B 64.29%). — [JudgeBench](https://arxiv.org/abs/2410.12784)
- On the knowledge category, the closest analogue to cultural-knowledge MCQ, GPT-4o (vanilla prompt) scored 44.16%, below chance. — [JudgeBench](https://arxiv.org/abs/2410.12784)
- Judge accuracy tracks the same model's accuracy as a solver: GPT-4o 54.57 solver vs 56.57 judge; Claude-3.5-Sonnet 64.57 vs 64.29; Llama-3.1-405B 57.71 vs 56.86; Gemini-1.5-Pro 40.29 vs 47.14. The authors conclude that the ability to verify pairs is "highly correlated" with the ability to solve the problem. Reasoning models judge much better: o3-mini-high 80.86%, o1-preview 75.43%, DeepSeek-R1 73.14%. — [JudgeBench](https://arxiv.org/abs/2410.12784)

**Multimodal judges (Chen et al., "MLLM-as-a-Judge", ICML 2024, PMLR 235):**
- Pair comparison: GPT-4V was 0.636 accurate with ties and 0.773 without ties, and agreed with humans 79.3% of the time (Gemini 72.4%). Scoring was much weaker: Pearson with human scores was 0.490 for GPT-4V, 0.304 for Gemini, 0.225 for LLaVA-1.5-13B and 0.170 for Qwen-VL-Max. — [MLLM-as-a-Judge](https://arxiv.org/abs/2402.04788)
- Biases: LLaVA copied the prompt's "ABCD" order in 88.2% of batch rankings (position bias). Lengthening answers without changing their meaning raised scores by about 0.6 points for GPT-4V and 0.75 for Gemini. Gemini, LLaVA and CogVLM rarely give low scores (high-score bias). — [MLLM-as-a-Judge](https://arxiv.org/abs/2402.04788)
- Multi-step chain-of-thought hurt GPT-4V as a judge on a subset: average score fell from 0.557 to 0.299. Giving a text-only judge a detailed image description raised its scoring Pearson from 0.299 to 0.435. — [MLLM-as-a-Judge](https://arxiv.org/abs/2402.04788)
- GPT-4V's verdicts are more consistent across six repetitions than Gemini's (pair comparison 0.836 vs 0.781). — [MLLM-as-a-Judge](https://arxiv.org/abs/2402.04788)

**VLM reward models / generative judges (Li et al., "VL-RewardBench", arXiv 2411.17451; CVPR 2025, venue unconfirmed):**
- Macro accuracy (random = 50%): GPT-4o 62.4% (65.4% overall in the abstract), Gemini-1.5-Pro 62.5%, Llama-3.2-90B 53.9%, Qwen2-VL-72B 43.0% ("struggles to surpass random guessing"), Llama-3.2-11B 42.8%, Qwen2-VL-7B 33.9%, GPT-4o-mini 44.8%. — [VL-RewardBench](https://arxiv.org/abs/2411.17451)
- Perception errors dominate: error rates on existence and recognition exceed 67%, against 41.8% on reasoning tasks. — [VL-RewardBench](https://arxiv.org/abs/2411.17451)
- Sampling more judgments and voting (K = 1→7) helped GPT-4o only slightly (60.3%→62.7%). It *lowered* Qwen2-VL-72B by 1.7 points and Molmo-72B by 2.6 points. — [VL-RewardBench](https://arxiv.org/abs/2411.17451)
- A judge much stronger than the candidates does help: GPT-4o as Best-of-8 selector raised LLaVA-OneVision-7B from 35.7% to 52.5% on MMMU-Pro. Judge accuracy on the benchmark correlated with Best-of-N gains (r = 0.946 / 0.914). — [VL-RewardBench](https://arxiv.org/abs/2411.17451)

**Option-letter (selection) bias in MCQ (Zheng et al., "Large Language Models Are Not Robust Multiple Choice Selectors", arXiv 2309.03882; ICLR 2024, venue unconfirmed):**
- Moving the gold answers to position A raised llama-30B's 0-shot MMLU accuracy from 53.1 to 68.2 (+15.2). Moving them to D lowered gpt-3.5-turbo from 67.2 to 60.9. The bias comes mainly from prior probability on option-ID tokens, and debiasing prompts or chain-of-thought did not remove it. — [PriDe paper](https://arxiv.org/abs/2309.03882)
- Averaged over 20 LLMs, cyclic-permutation debiasing added +4.9 accuracy points (×4 cost). PriDe (prior estimated on 5% of test, no labels, ×1.15 cost) added +1.2. — [PriDe paper](https://arxiv.org/abs/2309.03882)

### Inferences
- Gemma-4 31B is the strongest model in the stack. A Gemma judge would be a model judging itself plus weaker Qwen models. JudgeBench's judge ≈ solver result predicts that it would mostly re-state Gemma's own preference, which the stacker already uses at a fitted weight and temperature. Self-preference bias (Zheng et al.) pushes the same way.
- Both a Qwen3.5-9B judge and a zero-shot Gemma judge resemble the "open VLM as judge" setting, where VL-RewardBench and MLLM-as-a-Judge find near-chance accuracy on hard pairs. That is especially true for perception and recognition errors, which are probably the dominant failure mode in cultural VQA (identifying a place, dish or object).
- Any judge prompt that lists candidates ("Model 1 says B, Model 2 says D") adds a new position bias on top of the option-letter bias that the stacker already corrects with fitted letter biases. Removing it needs order permutation, which multiplies the cost.

### Gaps
- I found no published result on LLM/VLM judges for multiple-choice VQA in a low-resource language (Bangla) or for cultural-knowledge VQA specifically.
- Prometheus-Vision (an open VLM evaluator, ACL Findings 2024) was not fetched, so I have no numbers for it. It is a rubric-scoring judge for free-form answers in any case, not an MCQ selector.
- I did not verify the NeurIPS/ICLR/CVPR venue for Zheng et al., JudgeBench, VL-RewardBench and PriDe from the pages I read.

## Q2. Does self-verification / self-correction without external feedback, or multi-agent debate, beat simple voting?

### Takeaway
No. Without an external signal, self-correction tends to lower accuracy, and it does so most clearly on multiple-choice data with plausible distractors. Multi-agent debate does not beat majority voting or self-consistency at equal compute. Most of debate's gain comes from its voting component.

### Cited Findings
- Huang et al., "Large Language Models Cannot Self-Correct Reasoning Yet" (ICLR 2024): LLMs "struggle to self-correct their responses without external feedback, and at times, their performance even degrades after self-correction." — [Huang et al. 2024](https://arxiv.org/abs/2310.01798); [ICLR 2024 poster](https://iclr.cc/virtual/2024/poster/18956)
- In the same paper, on CommonSenseQA (a 5-option MCQ like this competition), GPT-3.5 is more likely to switch away from a correct answer, because "false answer options ... often appear somewhat relevant to the question". GPT-4-Turbo on CommonSenseQA went 84.0 → 81.5 (round 1) → 83.0 (round 2). Llama-2-70B-chat went 64.0 → 37.5 → 36.5. On GSM8K, GPT-3.5 went 75.9 → 74.7 and kept its initial answer 74.7% of the time. Among answers that changed, correct→incorrect was more common than incorrect→correct. — [Huang et al. 2024 (arXiv HTML v2)](https://arxiv.org/html/2310.01798v2)
- Same paper, multi-agent debate vs self-consistency at equal numbers of responses on GSM8K: SC@3 82.5; debate (6 responses) 83.2 vs SC@6 85.3; debate (9 responses) 83.0 vs SC@9 88.2 (single response 76.7). — [Huang et al. 2024](https://arxiv.org/abs/2310.01798)
- Huang et al. also note that earlier self-correction gains relied on oracle labels to decide when to stop, which makes them "indicative of an oracle's performance" and not a deployable method. — [Huang et al. 2024](https://arxiv.org/abs/2310.01798)
- Choi, Zhu & Li, "Debate or Vote: Which Yields Better Decisions in Multi-Agent LLMs?" (NeurIPS 2025): majority voting accounts for most of the gains of multi-agent debate. They model debate as a martingale, so debate alone does not raise expected correctness. With Qwen2.5-7B (5 agents, 7 benchmarks), averages were single agent 0.7205, majority vote 0.7691, decentralized debate 0.7377 (T=2), 0.7112 (T=3), 0.7050 (T=5). With Llama-3.1-8B: single 0.6203, MV 0.7242, best debate 0.6990. With Qwen2.5-32B on GSM8K: MV 0.9433 vs debate 0.80–0.94. — [Debate or Vote (arXiv)](https://arxiv.org/abs/2508.17536); [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/116557)
- Same paper: mean agent accuracy *fell* over debate rounds on several tasks (Qwen2.5-7B Formal Logic 0.4937 → 0.4048; GSM8K 0.7740 → 0.7293). The authors call this "subversion". Debate only clearly beat voting with an oracle that locks in correct answers (avg 0.8236 vs 0.7332 vanilla). Debate was marginally ahead on a few knowledge MCQ sets (MMLU Professional Medicine 0.8051 vs MV 0.7941; GPT-4 CommonsenseQA 0.8788 vs 0.8721). — [Debate or Vote](https://arxiv.org/abs/2508.17536)
- Chen et al., "Are More LLM Calls All You Need?" (NeurIPS 2024): accuracy of Vote and Filter-Vote (an LLM filters candidate answers, then votes) is non-monotonic in the number of calls. More calls help on "easy" queries and *hurt* on "hard" ones. On MMLU Physics (151 questions), Filter-Vote first got worse, then better. — [Chen et al. 2024](https://arxiv.org/abs/2403.02419); [NeurIPS 2024 poster](https://neurips.cc/virtual/2024/poster/93777)
- VLMs specifically. VISCO (Wu et al., arXiv 2412.02172): the best critique scores are GPT-4o 52.4 and Claude-3.5-Sonnet 51.3, against 86.5 for human experts. Open models under 70B mostly score below random at answer/step-level critique F1. Correction gain using the model's own critique vs a human critique: GPT-4o 28.8 vs 76.2, InternVL2-76B 11.7 vs 72.7. Self-critique gain is negative for some open models (LLaVA-v1.6-34B −1.7, DeepSeek-VL-7B −17.9). Perception critiques are worse than reasoning critiques: 38% of critique errors on reasoning tasks were caused by perception alone. — [VISCO](https://arxiv.org/abs/2412.02172)
- Sherlock (arXiv 2505.22651), per a search-result summary I did not read in full: self-correction inside VLM reasoning trajectories occurred in fewer than 10% of samples, only half of those led to a correct answer, and prompting with external critiques or self-correction prompts did not improve and could lower accuracy. — [Sherlock](https://arxiv.org/abs/2505.22651) (search snippet only)

### Inferences
- A "judge re-reads the image and the candidate answers and reconsiders" step is intrinsic self-correction with a different prompt. The evidence says to expect net zero or negative change, with correct→wrong flips on questions that have plausible distractors. Culturally confusable Bangla options (similar dishes, places, festivals) are exactly that kind of distractor.
- At equal compute, more independent votes (here: more option-order TTA, more tiles, more fine-tuned members) beat a debate/critique round.

### Gaps
- I could not retrieve the exact GPT-3.5 CommonSenseQA numbers from Huang et al.'s Table 3 (I recall roughly 75.8 → 38.1, but have not verified it, so do not cite it).
- I found no study of debate or self-correction for multilingual or cultural VQA.

## Q3. Do generative verifiers or reward models trained to judge correctness help, and what data do they need?

### Takeaway
Trained verifiers do beat prompted LLM judges, and they lift Best-of-N on math by large margins. The published gains, however, come from (a) tasks with many diverse sampled solutions and an easily checkable answer, and (b) tens of thousands of labelled correct/incorrect solutions. The closest Kaggle analogue (AIMO-2) gained only 0–3 points over majority voting with a 32B selector, and the winning team did not use it in its Kaggle submission under compute limits.

### Cited Findings
- Zhang et al., "Generative Verifiers: Reward Modeling as Next-Token Prediction" (GenRM; arXiv 2408.15240, Google DeepMind; ICLR 2025, venue unconfirmed): with Gemma-2-9B verifying Gemini-1.0-Pro solutions, Best-of-N on GSM8K rose from 73% to 93.4%. On algorithmic tasks it went 5% → 45.3%. In easy-to-hard transfer (trained on GSM8K), MATH went 28% → 44.6% and MMLU abstract algebra 37.9% → 53.5%. — [GenRM](https://arxiv.org/abs/2408.15240)
- GenRM-CoT beat prompted LLM-as-a-Judge at every model size, even though the judge was the larger Gemini 1.0 Pro. It was comparable to or slightly better than discriminative reward models. On MMLU college math Best-of-32: discriminative RM 53.0% vs GenRM-CoT 56.1%. — [GenRM](https://arxiv.org/abs/2408.15240)
- Data and compute: about 7.2K GSM8K training problems with up to 16 correct and 16 incorrect solutions each (sampled from 50 per problem); 50K–100K examples for the algorithmic tasks; synthetic verification rationales from Gemini 1.0 Pro, kept only when more than 50% agree with the answer checker; 300K training steps at batch 64. At inference, majority voting over K = 32 verification rationales is the default. — [GenRM](https://arxiv.org/abs/2408.15240)
- Reference-guided verification rationales help: with Gemma-7B on GSM8K, 91.7% with reference-guided rationales vs 87.8% without. — [GenRM](https://arxiv.org/abs/2408.15240)
- VL-RewardBench critic training: training LLaVA-OneVision-based critics gave +14.7% (pointwise) and +9.2% (pairwise) over the base model, but the trained critics still reached only 52.9% and 47.4% on the subset (around chance). — [VL-RewardBench](https://arxiv.org/abs/2411.17451)
- NVIDIA's AIMO-2 winning solution (Moshkov et al., arXiv 2504.16891): "We did not use GenSelect training or inference for the Kaggle submission" (limit: 5 h, offline, 4×L4). In their offline evaluation, GenSelect over maj@64 gained 0 to +3.3 points (e.g. 32B: AIME25 76.7 → 80.0, HMMT 70.9 → 73.5; 14B: AIME24/25 unchanged). — [AIMO-2 winning solution](https://arxiv.org/abs/2504.16891)
- GenSelect (arXiv 2507.17797) applied to DeepSeek-R1-0528 lifted HMMT-24-25 from 67.5 (maj@64) to 85.7 (search-result summary; gains were concentrated on HMMT). — [GenSelect](https://arxiv.org/abs/2507.17797) (search snippet)
- JudgeBench: fine-tuned judges (Prometheus2, Skywork-Critic) did not beat strong prompted judges on objectively-correct pairs (Prometheus2-7B 34.86%, Skywork-Critic-8B 53.43%). — [JudgeBench](https://arxiv.org/abs/2410.12784)

### Inferences
- The team has about 2,976 labelled training questions, and each model produces one distribution over 5 options (not many diverse reasoning chains). That is roughly two orders of magnitude less verifier training data than GenRM used. A "generative verifier" trained on it would essentially be another fine-tuned MCQ model with a yes/no head. That is worth having only as another *diverse* stack member, not as an arbiter.
- Verifiers shine when candidates are long reasoning chains with checkable intermediate steps (math, code). Cultural VQA errors are mostly "the model does not know/recognise this", with no reasoning chain to check, so the mechanism by which GenRM helps is largely absent.

### Gaps
- I found no generative-verifier result for MCQ VQA or for cultural/knowledge VQA, and none for training a verifier on fewer than about 5K examples.

## Q4. Does routing help: adjudicating only where models disagree or confidence is low? How much of the gap lives there?

### Takeaway
Routing by confidence or consistency is well supported, both in the literature and in this project's own data. Errors concentrate in low-margin questions, so most of the possible gain from an extra pass is captured by routing about 20% of questions. The catch is that those routed questions are the "hard" ones, where judges and voting are least reliable.

### Cited Findings
- Yue et al., "Large Language Model Cascades with Mixture of Thoughts Representations for Cost-efficient Reasoning" (arXiv 2310.03094; ICLR 2024, venue unconfirmed): the weak model's answer consistency (vote agreement ≥ τ, or agreement between two prompt styles) decides escalation from GPT-3.5 to GPT-4. This reached about 0.929 average accuracy vs 0.931 for GPT-4 CoT-SC at about 40% of the cost. On GSM8K: 0.951 at 0.425 relative cost vs 0.958 at 1.0. — [Yue et al.](https://arxiv.org/abs/2310.03094)
- Chen et al. (NeurIPS 2024): extra LLM calls (vote or filter-vote) help on easy queries and hurt on hard ones. Overall performance depends on the mix of difficulties. — [Are More LLM Calls All You Need?](https://arxiv.org/abs/2403.02419)
- This project: sending only the least-confident 20% of questions (by top-2 margin) to the tiled 31B pass gave the full tiling gain, 0.843 → 0.883 on 300 held-out questions (13 fixed, 1 broken, McNemar p = 0.002). Routing more than 20% stopped helping. — local: `/home/user/Lebu-2k/docs/onneshon_methods_explained.tex` (section "The confidence cascade")
- Debate or Vote: when debate is steered toward the majority ("MAD-Conformist/Follower"), it beats vanilla debate (0.7625/0.7629 vs 0.7332) but still does not clearly beat plain majority voting (0.7691). — [Debate or Vote](https://arxiv.org/abs/2508.17536)

### Inferences
- At 0.854 held-out (≈509/596 correct, ≈87 wrong), the most any routed step can recover is bounded by the stacker errors that fall in the routed subset. For a judge that picks only among the candidates' answers, it is bounded further by the "oracle" (questions where at least one member's argmax is right).
- On the routed subset the stacker is near a coin flip between its top two options. A judge must beat that, but JudgeBench and VL-RewardBench put open judges near 50% on exactly such hard pairs. Expected net gain is therefore small (in the range of a few questions out of 596, i.e. ≤ +0.5–1 point) and could be negative. One question is worth 0.17 points on 596, so gains of that size are not statistically detectable without McNemar on the disagreement counts.
- The project's own cascade shows the better use of a routed budget: more *evidence* (tiles, higher resolution, more option orders) on low-margin questions, not more *opinion* on the same evidence.

### Gaps
- The repo does not report (a) the disagreement rate between Gemma and the Qwen members on the 596 held-out questions, (b) the oracle accuracy of the stack, or (c) the stacker's accuracy within margin bins. These three numbers would directly bound what a judge could add. `validation_experiments.py` can already print oracle accuracy and error correlation for model pairs.

## Q5. When per-option probabilities exist, is a learned stacker as good as or better than an LLM judge? Any VQA- or ensemble-specific results?

### Takeaway
Yes. Published ensemble work favours aggregating the strongest model's own samples or scores over having an LLM "aggregate" mixed-quality candidates, and adding weaker models' outputs to an aggregator can lower accuracy. A CV-fitted stacker over calibrated per-option log-probabilities already does what a judge would do (weigh models, calibrate, fix letter bias) with no position or self-preference bias, at near-zero cost. I found no paper showing an LLM judge beating a calibrated probability stacker on MCQ.

### Cited Findings
- Li, Lin, Xia & Jin, "Rethinking Mixture-of-Agents: Is Mixing Different LLMs Beneficial?" (arXiv 2502.00674, Princeton): Self-MoA (aggregating samples from only the strongest model) beat standard mixed MoA by 6.6 points on AlpacaEval 2.0 (65.7 vs 59.1 LC win rate) and by 3.8% on average across MMLU, CRUX and MATH. Ensemble quality depends on both proposer quality and diversity (R² ≈ 0.7), with quality weighted more heavily. — [Rethinking MoA](https://arxiv.org/abs/2502.00674)
- Same paper, on MMLU-redux: adding Llama-3.1-8B outputs to the aggregator raised accuracy by about 2%, while adding DeepSeek-Coder-V2-Lite *lowered* it by more than 1.5%. Mixed MoA beat Self-MoA only when proposers were of similar quality, and then by 0.17–0.35 points. — [Rethinking MoA](https://arxiv.org/abs/2502.00674)
- Debate or Vote: across 7 benchmarks and multiple models, plain majority voting matched or beat LLM-mediated aggregation (debate) in most cases. — [Debate or Vote](https://arxiv.org/abs/2508.17536)
- Option-ID bias is large and needs either permutation or prior estimation to remove (cyclic permutation +4.9 pts averaged over 20 LLMs, at ×4 cost). A stacker with per-model, per-letter fitted biases handles this directly. — [PriDe paper](https://arxiv.org/abs/2309.03882); local: `docs/onneshon_methods_explained.tex` (Stacking section)
- VQA/multimodal: the only judge-over-candidates gain I found for VLMs is when the judge is much stronger than the candidates (GPT-4o selecting for LLaVA-OV-7B on MMMU-Pro: 35.7 → 52.5). Open VLM judges are at or below chance (Qwen2-VL-72B 43.0%). — [VL-RewardBench](https://arxiv.org/abs/2411.17451)
- This project: stacking a fine-tuned Qwen with Gemma 26B gave +3.4 points (0.7768 → 0.8104), while a zero-shot Qwen added nothing (0.7701). Diversity from fine-tuning is what made the weak model useful. — local: `docs/onneshon_methods_explained.tex`

### Inferences
- An LLM judge that reads the Qwen members' answers is the "Mixed-MoA aggregator" pattern with a strong aggregator and weaker proposers. Rethinking-MoA finds that this pattern underperforms using the strong model alone unless the proposers are of similar quality. Here the Qwen members (~0.73 held-out) are well below Gemma tiled (~0.84).
- The stacker's advantage is that it fixes how much to trust each model *on held-out data*. A judge decides this implicitly, per question, under conformity and self-preference pressures, with nothing calibrating it.

### Gaps
- I found no head-to-head paper comparing an LLM judge with a learned logit stacker on MCQ (text or VQA). The conclusion above is inferred from the MoA, voting and judge-accuracy literature.
- I found no published results on ensembling VLMs on MMBench/MMMU with a judge vs logit averaging.

## Q6. What would a 31B judge pass on ~30% of 10k Stage-2 questions cost on 2×T4, and does it fit?

### Takeaway
A single-token (scoring-only) Gemma-31B judge pass on 30% of 10k questions costs roughly 3.5–7.5 GPU-hours, which would consume most or all of the headroom the current Stage-2 plan has. A judge that *generates* a rationale is far out of budget on T4s.

### Cited Findings
- Measured Gemma-4 31B speeds on Kaggle 2×T4 (4-bit NF4, fp16 compute): about 4.2–4.5 s per question at 560 image tokens, 2.44 s at 280 tokens, and 8.9 s with 4 tiles. The Stage-2 budget is about 10,000 questions in ≤12 h, i.e. about 4.1–4.3 s per question in total. — local: `/home/user/Lebu-2k/docs/onneshon_methods_explained.tex`, `/home/user/Lebu-2k/docs/project_explained.tex`, `/home/user/Lebu-2k/gemma31b_cascade_submit.py` (`REL_SPEED`, "280 measured: 2.44 vs 4.20 s")
- The Stage-2 plan already in the repo is a 280-token base pass on all questions plus tiles on about 17%. — local: `docs/onneshon_methods_explained.tex`
- AIMO-2's winning team skipped their own generative selector in the Kaggle submission under a 5 h / 4×L4 limit. — [AIMO-2 winning solution](https://arxiv.org/abs/2504.16891)

### Inferences
- **Current plan already fills the budget.** 10,000 × 2.44 s ≈ 6.8 h, plus 1,700 × 8.9 s ≈ 4.2 h, totals ≈ 11.0 h before the Qwen members run. The 4-bit 31B needs both T4s, so the 9B models cannot overlap with it.
- **Scoring-only judge** (prompt = image + question + options + candidates' letters/short rationales; read the 5 letter logits in one forward pass): at least the base-pass cost, longer if rationales add tokens. 3,000 × 4.3 s ≈ 3.6 h; with tiles, 3,000 × 8.9 s ≈ 7.4 h. Two option/candidate orders for position debiasing roughly double that, partly offset by KV-prefix sharing. It would have to replace part of the tiling budget, which is a proven +4 points.
- **Generative (CoT) judge:** decoding a 4-bit 31B on T4 is memory-bandwidth-bound. The T4's spec bandwidth is about 320 GB/s and about 16–17 GB of weights are read per token, so the theoretical ceiling is about 19 tokens/s, and bitsandbytes NF4 kernels typically achieve a fraction of that. Assuming about 4–8 tokens/s (unmeasured), a 200-token rationale costs about 25–50 s per question, or about 20–40 h for 3,000 questions. That is infeasible; even 5% of questions would cost about 4–7 h.
- A 9B judge (Qwen3.5-9B, ~3.5 s per scoring pass) is cheaper, but it is weaker than the candidate it would overrule (Gemma), which is the worst case in the literature above.

### Gaps
- The Gemma-31B decode speed (tokens/s) on 2×T4 was not measured in the repo or found in a source. The generative-judge figures above rest on a bandwidth estimate and should be measured before any planning.
- The Qwen members' Stage-2 run time is not documented in the repo, so the true remaining headroom is unknown.

## Q7. Overall answer: would a model-as-a-judge raise this team's score, and which variants could plausibly help?

### Takeaway
A free-form "judge checks the other models' outputs and picks the answer" step is unlikely to raise the score and could lower it. The judge would be no stronger than the stack's best member, the evidence on self-correction, debate and open VLM judges is negative or neutral, and it would compete for the same T4 hours that buy proven gains (tiling, TTA). The variants worth testing turn the judge into *extra features for the stacker* on low-margin questions, never into an override, and only if cheap.

### Cited Findings
- Judges are not better than solvers (JudgeBench), open VLM judges are near chance (VL-RewardBench, MLLM-as-a-Judge), self-correction on MCQ with plausible distractors flips correct answers (Huang et al.), and debate does not beat voting (Huang et al.; Debate or Vote). — [JudgeBench](https://arxiv.org/abs/2410.12784); [VL-RewardBench](https://arxiv.org/abs/2411.17451); [MLLM-as-a-Judge](https://arxiv.org/abs/2402.04788); [Huang et al.](https://arxiv.org/abs/2310.01798); [Debate or Vote](https://arxiv.org/abs/2508.17536)
- Judges help when they hold information the candidates lack: a reference answer cut GPT-4's math-judging failures from 14/20 to 3/20, and reference-guided rationales improved GenRM (91.7 vs 87.8). — [Zheng et al.](https://arxiv.org/abs/2306.05685); [GenRM](https://arxiv.org/abs/2408.15240)
- Judges also help when they are much stronger than the candidates (GPT-4o over LLaVA-OV-7B: +16.8 points on MMMU-Pro Best-of-8). — [VL-RewardBench](https://arxiv.org/abs/2411.17451)
- Trained verifiers beat prompted judges, but need large labelled solution sets. — [GenRM](https://arxiv.org/abs/2408.15240)

### Inferences
These are my recommendations, ranked by expected value per T4-hour. All are untested on this data.
1. **Do not override; add features.** On the ~20–30% lowest-margin questions, run Gemma-31B scoring-only verification prompts for the stacker's top-2 options ("Is option X the correct answer? Yes/No"), reusing the image+question KV prefix. Feed log P(Yes) − log P(No) for each into the stacker as an extra feature, fitted with the same 5-fold CV on the 596 held-out questions. This keeps calibration and letter-bias correction, and lets CV set the weight to ~0 if it is useless. Cost ≈ 1–1.3 base passes on the routed subset.
2. **Prefer more evidence over more opinion.** The same routed hours spent on tiles, higher resolution or more option orders have in-project evidence (+4 points, 13 fixed vs 1 broken). Judge-style passes have no such evidence. Self-consistency beats debate at equal compute in the literature.
3. **Judge with information the candidates lack.** If anything judge-like is tried, give the judge something new: retrieved Bangladesh-specific text or images for the question's entities (RAG), or OCR of text in the image. The reference-guided results in Zheng et al. and GenRM point this way. Without new information, the judge mostly re-expresses Gemma's prior.
4. **If a judge override is tested anyway:** route only where Gemma and the stacker disagree or the stack margin is below a threshold, let it choose only between the top-2 options, permute candidate order (≥2 orders) to cancel position bias, hide which model proposed what (to reduce self-preference and conformity), and require a McNemar test on held-out (fixed vs broken counts) before adopting it. Ship it only if fixed exceeds broken by a margin that survives nested CV.
5. **Skip** generative CoT judges (out of budget on T4), multi-agent debate (does not beat voting), Qwen-9B as judge of Gemma (weaker judge), and training a GenRM-style verifier (needs far more labelled solutions than the 2,976 training questions provide). A trained yes/no verifier is useful only as another diverse stack member.
6. **Measure first.** Compute (a) disagreement rate, (b) oracle accuracy and (c) stacker accuracy per margin bin on the 596 held-out questions. If the oracle is only a few points above 0.854, no selector-style judge can add more than that.

### Gaps
- I found no direct evidence (paper or Kaggle write-up) of an LLM/VLM judge layered on top of a calibrated logit stacker for MCQ VQA, in either direction. The recommendation is an inference from adjacent results.
- The expected-gain range (≤ +0.5–1 point, possibly negative) is my estimate, not a measured or published figure.
