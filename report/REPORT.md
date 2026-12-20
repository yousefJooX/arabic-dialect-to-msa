# Arabic Dialect-to-MSA Rewriting with a Fine-Tuned Decoder-Only LLM

**NLP Final Project — Project 5 · Helwan National University, Faculty of Computers and IT · 2026/2027**
**Author:** Yousef ("Joox") — solo project (approved by the course instructor)
**Repository:** `github.com/yousefJooX/arabic-dialect-to-msa`

---

## 1. Summary

Given a sentence in one of five Arabic city dialects, the system rewrites it as Modern Standard Arabic (MSA), keeping its meaning, named entities and register. The submitted system is **Qwen3-4B-Instruct-2507 adapted with supervised fine-tuning (SFT) using LoRA**, with the loss on the MSA tokens only.

On the official MADAR **test** split (10,000 pairs, one run, identical decoding for every system):

| System (test) | BLEU | chrF++ | BERTScore F1 | Copy % | Invalid % |
|---|---:|---:|---:|---:|---:|
| E0 · Identity baseline (output = input) | 2.82 | 21.74 | 76.64 | 100 | 0.01 |
| E1 · Qwen3-4B-Instruct, zero-shot (unadapted baseline) | 4.75 | 25.36 | 79.24 | 7.81 | 0.03 |
| **E2 · Qwen3-4B-Instruct + SFT-LoRA (submitted)** | **18.35** | **39.49** | **84.50** | **0.01** | **0.05** |

SFT adds **+14.1 chrF++** over the same model zero-shot and **+17.8** over copying. A validated LLM judge (κ = 0.925 against human ratings) shows that **meaning preservation is the same for E1 and E2; the gain comes from actually rewriting into MSA**. Faithful *and* MSA outputs: E1 23.5%, E2 62.5%.

## 2. Task setup, data and compliance (rubric: 1.5)

**Prompt and output format.** One shared prompt builder (`src/dialect_msa/prompts.py`) serves every system. It is rendered with the model's own chat template:

- System: *"Rewrite the sentence from Arabic dialect into MSA. Output the sentence only."* (in Arabic)
- User: `اللهجة: <city name in Arabic>` + newline + `الجملة: <dialect sentence>`
- Expected output: the MSA sentence only. Training targets are the raw MADAR MSA references followed by EOS.

**Dataset.** MADAR Parallel Corpus, **Corpus-6**, v1.1 (CAMeL Lab). Travel-domain sentences, each translated into several city dialects and aligned with MSA.

- **Dialect selection:** all five Corpus-6 city dialects: **Cairo (CAI), Beirut (BEI), Doha (DOH), Tunis (TUN), Rabat (RAB)**. They cover Egyptian, Levantine, Gulf and two Maghrebi varieties.
- **Official splits are used as given:** per city 9,000 train / 1,000 dev / 2,000 test, so **45,000 / 5,000 / 10,000** dialect–MSA pairs in total. Every pair joins a dialect row to its MSA row on the shared sentence ID. Every ID belongs to exactly one split (checked).
- **Use of each split:** train is for SFT only. Dev selects the epoch and is used for every development decision. **Test was used once, for the final numbers** (Section 4), never for training, prompts or selection.

**Leakage check.** No sentence ID appears in two splits. A text-level check found that 144 test dialect inputs (1.44%) also occur, as strings, in train. They are short, common travel phrases such as greetings. The official test split was kept intact, and this overlap is reported: E2 scores 41.9 chrF++ on these 144 rows versus 39.7 on the rest.

**Access terms.** MADAR was obtained by registration under its licence, which allows research and evaluation and forbids redistribution. Accordingly, **the repository and this report contain no MADAR sentences, processed splits, model outputs or adapters**. Examples in this report are English glosses. Data and outputs live only in local, git-ignored folders and in private Kaggle datasets.

**Data quirks found and decisions.**
- *CSV quote escaping:* 0.8% of pairs keep MADAR's CSV escaping (`"…""x""…"`). Every quote in the data follows this one pattern. Unescaping hypotheses and references the same way changes macro chrF++ by at most +0.05 for every system and leaves the ranking unchanged, so all text is scored as it is.
- *Possibly misaligned references:* 0.65% of train pairs have a reference/source length ratio above 3 or below 1/3. They were kept and are analysed in Section 6.

## 3. Model choice and adaptation (rubric: 2)

**Model card**

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Type | Decoder-only causal LM, instruction-tuned, 4.0B parameters, no thinking mode |
| Licence | Apache-2.0 |
| Adaptation | SFT with LoRA (Option A), loss on the response tokens only |
| Quantisation | None (bf16 for training, fp16 for test inference on T4) |
| Prior tuning on MADAR | None known |

**Why this model.** It is a decoder-only model with strong multilingual and Arabic coverage, small enough to fine-tune on one GPU and to run on free Kaggle T4s. Its tokenizer handles Arabic efficiently: a full training example averages 76.5 tokens, prompt included. It is instruction-tuned, so the zero-shot baseline E1 is meaningful. A Qwen3-32B zero-shot run on dev (29.10 chrF++) confirmed that size alone does not solve the task: the fine-tuned 4B model beats it by 10 points.

**Training objective.** Causal-LM cross-entropy on `prompt + MSA reference + EOS`. All prompt tokens get label `-100`, so only the MSA answer and the EOS token carry loss (`src/dialect_msa/sft_data.py`, unit-tested). The EOS teaches the model to stop.

**Training configuration (E2)**

| Setting | Value |
|---|---|
| LoRA | r = 16, α = 32, dropout 0.05 on `q, k, v, o, gate, up, down` projections |
| Trainable parameters | 33,030,144 (0.81% of the model) |
| Optimiser and schedule | AdamW, learning rate 1e-4, 100 warmup steps, linear decay |
| Batch | 8 × 2 gradient accumulation = effective 16; length-grouped sampling |
| Epochs | 2, with dev scored after each epoch |
| Precision | bf16 |
| Tokens per epoch | 3,441,370 (709,720 answer tokens); mean example 76.5 tokens, longest 273 |
| Seed | 42 |

**Use of validation data.** After each epoch the adapter was saved and scored on the full dev set. Dev chrF++ was **39.26 after epoch 1 and 38.53 after epoch 2**, while training loss kept falling (0.75 → 0.41): mild overfitting. **Epoch 1 was selected on dev.** The test set was not involved. The test score of the selected checkpoint (39.49) is in line with its dev score, so the selection did not overfit dev.

**Pipeline checks before full training.** These were done in order: LoRA implemented from scratch on random tensors (notebook 04); an end-to-end smoke test with Qwen3-0.6B on a Kaggle T4 (notebook 05); a 60-step sanity run of the 4B model (loss 3.60 → 1.81, dev chrF++ 23.7 → 30.1 on 100 rows). A label check confirms that the supervised tokens decode exactly to the reference plus EOS.

## 4. Quantitative evaluation (rubric: 2.5)

**Metrics.** All metrics come from `src/dialect_msa/metrics.py` and are applied identically to every system:

- **sacreBLEU** — signature `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- **chrF++ (primary)** — signature `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`
- **BERTScore F1** — `bert-base-multilingual-cased`, layer 9, no baseline rescaling (scores sit around 70–100)
- **Copy rate** — share of outputs identical to the input
- **Invalid rate** — empty output, no Arabic letters, or ≥ 6 words with fewer than half unique. Invalid outputs stay in the denominator of every metric.

All scores are on **raw text** with sacreBLEU defaults, per city and as a **macro average** over the five cities. A normalised diagnostic variant (no diacritics or tatweel, unified alef/yaa/taa marbuta, no space before punctuation) is also computed. It does not change any conclusion.

**Decoding (identical for E1 and E2).** Greedy decoding, `max_new_tokens = 96` (the 99th-percentile reference is 22 words), stopping at the chat template's EOS, batch 16, fp16 on Tesla T4. Prompts and references always fit the context window (longest training example: 273 tokens), so no input is truncated. Only 0.05% (E1) and 0.01% (E2) of test outputs reach the token limit.

**Output parsing.** One deterministic parser (`src/dialect_msa/parse.py`, 16 unit tests) is applied to every system. It picks the answer line, then strips wrapping quotes or bold and known labels such as "MSA:". It never edits the sentence itself.

**Main results (test, 10,000 pairs).** See the table in Section 1. Per dialect (chrF++):

| | Cairo | Beirut | Doha | Tunis | Rabat | Macro |
|---|---:|---:|---:|---:|---:|---:|
| E0 Identity | 24.39 | 20.59 | 24.60 | 18.18 | 20.93 | 21.74 |
| E1 Zero-shot | 30.10 | 24.64 | 28.75 | 20.00 | 23.30 | 25.36 |
| **E2 SFT-LoRA** | **41.31** | **39.48** | **41.62** | **36.63** | **38.40** | **39.49** |

**Degenerate outputs (test).** E1: 3 outputs with no Arabic letters (0.03%), and it copies 7.81% of inputs unchanged (13.25% for Tunis). E2: 5 repetitive outputs (0.05%) and 1 copy. Mean output length: E1 5.9 words, E2 7.7 words, references 8.0 words. E1 under-generates (0.76 of reference length), while E2 matches the reference length (0.99).

**Per-dialect discussion.**
- **Identity overlap differs a lot by dialect.** Cairo and Doha already share about 24 chrF++ with MSA, while Tunis shares 18. The Maghrebi dialects (Tunis, Rabat) are the furthest from MSA.
- **Zero-shot helps least where it is most needed.** E1 gains +5.7 over identity for Cairo but only +1.8 for Tunis and +2.4 for Rabat, and it copies the most Tunisian inputs. It handles high-resource dialects and fails on Maghrebi ones.
- **SFT helps the hardest dialects most.** Tunis +16.6 and Rabat +15.1 over zero-shot, against Cairo +11.2. The spread between the best and worst city shrinks from 10.1 points (E1) to 5.0 (E2). Tunis remains the hardest dialect for every system.

**Reproduction check (fp16 vs bf16).** E2's dev scores came from bf16 on an A40, and the test run used fp16 on a T4. On the same 500 dev rows, 87.0% of E2 outputs are identical across the two setups, with the same chrF++ (38.27 vs 38.02). For E1 (fp16 in both), 99.2% are identical. Training was also re-run from scratch, and it reproduced the epoch-1 dev score exactly (39.26).

## 5. Reproducibility and compute (rubric: 1)

| Run | Hardware | Time | Notes |
|---|---|---|---|
| E2 training (2 epochs + dev scoring) | 1× NVIDIA A40 48 GB (RunPod) | 72.6 min | peak 30.0 GB; bf16 |
| E2 dev scoring (5,000 rows) | A40 | ≈ 5 min per epoch | batch 64 |
| Test generation, E1 and E2 in parallel | 2× Tesla T4 16 GB (Kaggle) | E1 28 min, E2 45 min | fp16, batch 16 |
| LLM judge, 500 rows | 2× T4 (Kaggle) | 96 min | Gemma 4 31B NF4, fp16 |

- **Seeds:** 42 for training, data sampling, the human-evaluation sample and the judge sample. Decoding is greedy, so it is deterministic up to GPU numerics.
- **Libraries:** training used torch 2.8.0+cu128, transformers 5.27.1, peft 0.22.0. Test inference and the judge used torch 2.11.0+cu130, transformers 5.27.1, peft 0.22.0, bitsandbytes 0.51.0. Scoring used sacrebleu 2.6.0 and bert-score 0.3.13. The local environment is pinned in `uv.lock`.
- **Code:** a small tested package `src/dialect_msa/` (prompts, generation, parser, metrics, SFT data, prediction, judge; 77 unit tests) and numbered notebooks 01–09. Every command and setting is listed in the repository README. Aggregate results are in `results/`.
- **Engineering issues met and fixed during the run** (they cost two restarts of the training pod): transformers 5 tries to fetch hub kernels by default, which crashed model loading on the pod and then BERTScore's encoder; fixed with `USE_HUB_KERNELS=NO`. bert-score 0.3.13 also crashes on an empty hypothesis under transformers 5; such hypotheses now get F1 = 0, with a test.

## 6. Error analysis

`scripts/error_analysis.py` compares E1 and E2 sentence by sentence on the test set. Every pattern below also appears on dev.

| Finding (test) | E1 | E2 |
|---|---:|---:|
| Output words that are copied, dialect-only words¹ | 14.25% | 0.63% |
| Sentences with at least one such word | 49.2% | 3.8% |
| Reference words recovered, word seen 50+ times in training | 31.3% | 59.9% |
| Reference words recovered, word never seen in training | 11.1% | 9.0% |
| Sentence chrF++, input contains a word unseen in training | 24.5 | 35.1 (42.3 otherwise) |
| Sentence chrF++, input already close to MSA (identity chrF++ ≥ 60, n = 228) | 70.4 | 68.5 |
| Sentences where E2 beats / ties / loses to E1 | | 75.5 / 6.8 / 17.7% |

¹ Seen in training inputs but never in training references. For E2 this is an upper bound: most remaining hits are MSA words missing from the training references.

1. **Dialect residue (E1's main error).** Zero-shot leaves about one word in seven in dialect, worst in Tunis (20%) and Rabat (18%). The leftovers are typical dialect function words (Maghrebi words for "please", "going to" and the possessive marker; Levantine "where"; Egyptian "only"). SFT removes almost all of them.
2. **Rare-word substitution (E2's main error).** For words never seen in training, E2 recovers *fewer* reference words than zero-shot (9.0% vs 11.1%). Instead, it confidently writes a frequent training word. Examples from the human evaluation (glossed): *fork → room key*, *engine → brakes*, *knife → key*, *glass → fish*, *cheeseburger → piece of cheese*, *low-calorie → not allowed*.
3. **Hallucination on some short inputs.** For example, a 2-word wish (*"sweet dreams"*) became an unrelated birthday greeting. Short inputs are not systematically worse, though (1–3-word inputs: E2 38.6 vs 39.8–40.7 for longer ones), so these are isolated cases.
4. **Over-rewriting.** When the input is already almost MSA, zero-shot keeps it and wins (70.4 vs 68.5). E2 rewrites into MADAR's preferred phrasing anyway.
5. **Single-reference penalty.** Many E2 "losses" are valid paraphrases (*half an hour → thirty minutes*, *gate → entrance*), which chrF++ against one reference counts as errors. Section 7 measures meaning directly.
6. **Noisy references.** On the 86 pairs with a suspicious length ratio, both systems score far lower (E1 9.2, E2 16.6). Several references in the human sample do not match their source.
7. **Rare degenerate outputs.** 0.27% of E2 outputs contain foreign-script letters (one replaced "palace" with the Russian word for it). E1: 0.6%.

### Individual: a concrete error I encountered

While rating 100 E2 test outputs by hand, the error I noticed most was that the model **replaces rare words with other, more common words**. The output is fluent, correct MSA, so it looks right, but the meaning has changed. In my notes, a fork became a room key (Rabat), an engine became the brakes (Tunis) and a knife became a key (Doha). This is worse than leaving a dialect word in the output, because a reader who does not see the source cannot tell that anything is wrong. The error analysis explains why it happens: fine-tuning taught the model MADAR's frequent vocabulary, so when it meets a word it never saw in training, it falls back on a word it knows. For reference words never seen in training, E2 recovers fewer of them than the zero-shot model (9.0% vs 11.1%). More epochs would not fix this, since epoch 2 already overfitted. The model needs more lexical coverage, for example more varied training data or a dialect lexicon in the prompt.

## 7. B1 — Improved evaluation: human ratings and a validated LLM judge (bonus: 2)

**Human evaluation.** The author rated 100 E2 test outputs (20 per city, seed 42) on two questions:
- **meaning** (1–5): does the output keep the meaning of the dialect input? A valid paraphrase keeps full credit.
- **dialect_left** (0/1): is any dialect word or construction left?

Mean meaning was 3.65; 56% of outputs were rated acceptable (≥ 4) and 3% still had dialect.

**LLM judge.** Gemma 4 31B-it (`unsloth/gemma-4-31B-it-unsloth-bnb-4bit`, NF4, Apache-2.0; greedy, thinking off) answered the same two questions with the same rubric. It was given the city, source, reference and candidate, never the system name or the human ratings. The validity rule was fixed before any judge score was seen: **quadratic-weighted Cohen's κ on meaning ≥ 0.6** (our κ implementation matches scikit-learn's).

| Agreement, judge vs human (100 rows) | Value |
|---|---:|
| **κ, meaning, quadratic-weighted** | **0.925** |
| κ, meaning, unweighted | 0.657 |
| κ, acceptable (≥ 4) | 0.899 |
| Exact agreement / within one point | 75% / 98% |
| Mean meaning, human / judge | 3.65 / 3.58 |

The judge is **valid for meaning**, and slightly stricter than the human. **Dialect residue could not be validated**: with only 3 positive human labels among E2's outputs, κ is 0. A valid check would need a sample with more dialectal outputs, such as E1's.

**What the validated judge shows (200 other test sentences, E1 and E2 outputs shuffled together):**

| | E1 zero-shot | E2 SFT-LoRA |
|---|---:|---:|
| Mean meaning (1–5) | 3.82 | 3.80 |
| Dialect left | 60.0% | 2.5% |
| **Meaning kept and output in MSA** | **23.5%** | **62.5%** |
| Paired: E2 better / tie / E1 better | 27% / 44% / 29% | |

Meaning preservation is the same for both systems, so the chrF++ gain is not "better meaning". Zero-shot preserves meaning mainly by *not rewriting*: 38% of its outputs are faithful but still dialectal. Counting outputs that solve the actual task (faithful **and** MSA), SFT succeeds 2.7× as often. The judge's dialect rate for E1 (60%) agrees with the independent lexical residue measure (49% of sentences), which supports the dialect half of the judge as well.

## 8. B2 — Robustness to an unseen dialect: leave-one-dialect-out (bonus: 3)

**Question.** Does SFT on some dialects transfer to a dialect never seen in fine-tuning?

**Setup.** E2's recipe trained on four cities only (36,000 pairs; **Rabat removed**), stopped after epoch 1 with the same learning-rate schedule as E2. It ran on 2× T4 (Kaggle) with DDP, fp16 and gradient checkpointing. It was tested on the full test split with identical decoding. The four seen cities serve as the control for the different hardware and precision.

**Results (test, chrF++).**

| chrF++ (test) | Cairo | Beirut | Doha | Tunis | **Rabat** | Macro |
|---|---:|---:|---:|---:|---:|---:|
| E1 zero-shot | 30.10 | 24.64 | 28.75 | 20.00 | **23.30** | 25.36 |
| E2 trained on all 5 | 41.31 | 39.48 | 41.62 | 36.63 | **38.40** | 39.49 |
| LODO trained without Rabat | 42.45 | 40.97 | 42.79 | 36.93 | **34.31** | 39.49 |

On Rabat: BLEU E1 3.67, E2 17.54, LODO 12.99; dialect words left in the output E1 17.98%, E2 0.54%, LODO 0.84%.

**Interpretation.**
1. *The skill transfers.* Without a single Rabat training pair, LODO scores +11.0 over zero-shot on Rabat: 72.9% of E2's Rabat gain survives.
2. *It still writes MSA.* Its dialect residue on Rabat (0.84%) is close to E2's and far from zero-shot's.
3. *What is lost is vocabulary.* BLEU falls more than chrF++ (−26% vs −11% relative to E2): the model has not learned Rabat-specific words.
4. *Control.* The seen cities score +1.0 above E2 on average, so removing Rabat did not hurt them; part of this may come from the different hardware and precision. Against this shift, never seeing Rabat costs about 5.1 chrF++. Tunis gains the least (+0.3), consistent with Rabat data helping Tunis in E2; one run cannot confirm this.

## 9. Limitations and contamination

- **Contamination.** MADAR has been public since 2018, and Qwen3's pretraining data is undisclosed, so the base model may have seen MADAR sentences. This risk is the same for E1 and E2, so the measured *gain* from SFT is not explained by it. Absolute zero-shot scores may be optimistic.
- **One reference, one domain.** chrF++ against a single reference penalises valid paraphrases (Section 6.5), and MADAR is travel-domain only, so results may not transfer to other domains such as social media.
- **One human rater.** The human evaluation has a single annotator, the author. The dialect-residue half of the judge is not validated.
- **No sampling variance.** All decoding is greedy, so there is one run per system. Training was repeated once with identical results.

## 10. Conclusion

A 4B decoder-only model fine-tuned with LoRA on 45k MADAR pairs rewrites five city dialects into MSA at 39.5 chrF++ on the held-out test set, +14.1 over the same model zero-shot. The largest gains are on the dialects furthest from MSA. A human-validated LLM judge shows what the gain consists of: SFT does not preserve meaning better, it actually produces MSA where the zero-shot model leaves dialect. The main remaining error is confident substitution of rare content words, which future work should address with broader lexical coverage rather than longer training.
