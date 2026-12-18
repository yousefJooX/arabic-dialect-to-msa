# Arabic Dialect-to-MSA Rewriting with Decoder-Only LLMs

Fine-tuning a decoder-only LLM to rewrite sentences from five Arabic city dialects into Modern Standard Arabic (MSA) while keeping their meaning, named entities and register.

![Python](https://img.shields.io/badge/python-3.11-blue)
![Transformers](https://img.shields.io/badge/transformers-5.27-orange)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-green)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

> Final project for the NLP course at Helwan National University (2026/2027). **Report: [`report/REPORT.pdf`](report/REPORT.pdf).**

## Key result

On the held-out MADAR **test** split (5 cities × 2,000 sentences, one run), **Qwen3-4B-Instruct with SFT-LoRA reaches 39.49 chrF++**:

- **+14.1** over the same model zero-shot (25.36).
- **+17.8** over copying the input unchanged (21.74).
- It almost never copies the input (0.01%), and 0.05% of its outputs are invalid.

| System (test, 10,000 pairs) | BLEU | chrF++ | BERTScore F1 | Copy % | Invalid % |
|---|---:|---:|---:|---:|---:|
| E0 · Identity (output = input) | 2.82 | 21.74 | 76.64 | 100 | 0.01 |
| E1 · Qwen3-4B-Instruct, zero-shot | 4.75 | 25.36 | 79.24 | 7.81 | 0.03 |
| **E2 · Qwen3-4B-Instruct + SFT-LoRA** | **18.35** | **39.49** | **84.50** | **0.01** | **0.05** |

chrF++ per dialect (test):

| | Cairo | Beirut | Doha | Tunis | Rabat |
|---|---:|---:|---:|---:|---:|
| E0 · Identity | 24.39 | 20.59 | 24.60 | 18.18 | 20.93 |
| E1 · 4B zero-shot | 30.10 | 24.64 | 28.75 | 20.00 | 23.30 |
| **E2 · 4B + SFT-LoRA** | **41.31** | **39.48** | **41.62** | **36.63** | **38.40** |

<p align="center"><img src="assets/figures/fig1_results.svg" alt="Figure 1: chrF++ per dialect on the test split for E0, E1 and E2" width="100%"></p>

Fine-tuning helps the hardest dialects most: Tunis gains +16.6 chrF++ over 4B zero-shot. The gap between the best and the worst city shrinks from about 10 points to 5. The test score (39.49) matches the dev score (39.26), so choosing the epoch on dev did not inflate the result.

**Dev split** (5 × 1,000; also used to pick the epoch). It includes a zero-shot model 8× larger, which was run on dev only:

| System (dev, 5,000 pairs) | BLEU | chrF++ | BERTScore F1 | Copy % | Invalid % |
|---|---:|---:|---:|---:|---:|
| E0 · Identity | 2.46 | 21.88 | 76.69 | 100 | 0 |
| E1 · Qwen3-4B-Instruct, zero-shot | 4.56 | 25.66 | 79.52 | 7.20 | 0.02 |
| E1 · Qwen3-32B (NF4), zero-shot | 6.72 | 29.10 | 81.05 | 1.92 | 0 |
| **E2 · Qwen3-4B-Instruct + SFT-LoRA** | **17.66** | **39.26** | **84.57** | **0.04** | **0** |

## The task

Arabic is diglossic: people speak and write online in their city's dialect, while formal text uses MSA. Given a dialect sentence and its city, the model outputs only the MSA version.

| Dialect | Input | Output (MSA) |
|---|---|---|
| Cairo | أنا عايز أروح المطار. | أريد الذهاب إلى المطار. |
| Beirut | وين بدي روح؟ | إلى أين أذهب؟ |

*These examples are invented for illustration and are not taken from the dataset.*

**Data:** MADAR Parallel Corpus, Corpus-6. Dialects: Cairo, Beirut, Doha, Tunis and Rabat. Official splits per city: 9,000 train / 1,000 dev / 2,000 test, giving **45,000 / 5,000 / 10,000** pairs in total. Each split is checked for ID and text leakage.

## Method

<p align="center"><img src="assets/figures/fig2_pipeline.svg" alt="Figure 2: system overview" width="100%"></p>

**Training (E2):** supervised fine-tuning with LoRA. The causal-LM loss covers **only the MSA answer tokens**: prompt tokens are labelled `-100`, and an EOS token closes every answer so the model learns to stop.

<p align="center"><img src="assets/figures/fig3_training.svg" alt="Figure 3: LoRA layer and response-only loss masking" width="100%"></p>

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507` (bf16) |
| LoRA | r = 16, α = 32, dropout 0.05 on `q, k, v, o, gate, up, down` projections |
| Trainable parameters | 33.0M (0.81%) |
| Optimiser | AdamW, lr 1e-4, 100 warmup steps, linear decay |
| Batch | 8 × 2 gradient accumulation (effective 16), length-grouped sampling |
| Epochs | 2; the best epoch is selected by dev chrF++ (epoch 1: 39.26, epoch 2: 38.53) |
| Hardware | 1 × NVIDIA A40 (RunPod), 72.6 min, 30.0 GB peak memory |
| Seed | 42; two independent runs gave identical losses and scores |

<p align="center"><img src="assets/figures/fig4_dynamics.svg" alt="Figure 4: training loss and dev chrF++ per epoch" width="100%"></p>

**A fair comparison:** every system uses the same prompt builder, greedy decoding with `max_new_tokens=96`, and the same output parser. The parser removes only the wrapping around the answer (labels, quotes, extra lines) and never edits the translation itself.

## Evaluation

| Metric | What it measures |
|---|---|
| sacreBLEU | Word n-gram overlap with the MSA reference |
| chrF++ (**primary**) | Character + word n-gram F-score, robust to Arabic morphology |
| BERTScore F1 | Semantic similarity (`bert-base-multilingual-cased`, layer 9, no rescaling) |
| Copy rate | Share of outputs identical to the input, i.e. the trivial strategy |
| Invalid rate | Empty, non-Arabic or repetitive outputs. These stay in the denominator of every metric |

All metrics are reported per dialect and as a macro average. The main scores are computed on raw text with sacreBLEU defaults. A normalized variant (no diacritics or tatweel, unified alef/yaa/taa marbuta, no space before punctuation) is reported as a secondary diagnostic.

Signatures:

- BLEU `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- chrF++ `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`

## Error analysis

`scripts/error_analysis.py` compares E1 and E2 sentence by sentence on the test split. The patterns below also appear on dev.

| Finding (test) | E1 zero-shot | E2 SFT-LoRA |
|---|---:|---:|
| Output words copied from the dialect input that are dialect-only¹ | 14.25% | 0.63% |
| Output length / reference length | 0.76 | 0.99 |
| Reference words recovered: word seen 50+ times in training | 31.3% | 59.9% |
| Reference words recovered: word never seen in training | 11.1% | 9.0% |
| Sentence chrF++ when the input has a word never seen in training | 24.5 | 35.1 (vs 42.3 without) |
| Sentence chrF++ when the input is already close to MSA (identity chrF++ ≥ 60, n = 228) | 70.4 | 68.5 |
| Sentences where E2 beats / ties / loses to E1 (±1 chrF++) | | 75.5% / 6.8% / 17.7% |
| Outputs with foreign-script letters not in the input | 0.6% | 0.27% |

¹ Words seen in training inputs but never in training references. For E2 this is an upper bound: most of its remaining hits are MSA words that are simply missing from the training references.

<p align="center"><img src="assets/figures/fig5_errors.svg" alt="Figure 5: reference-word recall by training frequency, and sentence chrF++ by input closeness to MSA" width="100%"></p>

- **Dialect residue is solved, meaning drift is not.** Zero-shot leaves about one dialect word in seven (worst in Tunis and Rabat). E2 removes almost all of them, but for words it never saw in training it recovers fewer reference words than zero-shot, and it substitutes a frequent training word instead.
- **Over-rewriting.** When the input is already almost MSA, zero-shot keeps it and wins. E2 rewrites it into MADAR's style anyway.
- **Valid paraphrases are penalised.** Many of E2's losses are correct MSA in different words (for example *half an hour* → *thirty minutes*), which a single-reference metric counts as errors.
- **Noisy references.** On the 86 pairs with a suspicious length ratio (> 3 or < 1/3), both systems score far lower (E1 9.2, E2 16.6).
- **Quote escaping.** The 75 test references with MADAR's CSV escaping (`""`) score lower for E2 (31.2 vs 39.8 otherwise). This changes macro chrF++ by at most 0.05, so the text is scored as it is.
- **Overlap with training.** The 144 test inputs that also appear in train score only slightly higher (E2 41.9 vs 39.7).
- **Short inputs** are not systematically worse; the occasional hallucinations on 1–3 word inputs are isolated cases.

## Human evaluation and LLM judge (B1)

The author rated 100 E2 test outputs (20 per city) by hand: **meaning** (1–5, against the dialect input) and **dialect left** (0/1). An LLM judge, Gemma 4 31B-it (NF4, greedy, thinking off), rated the same rows with the same rubric, without seeing the system names or the human ratings. The validity rule was fixed before any judge score was seen: quadratic-weighted Cohen's κ on meaning ≥ 0.6.

| Agreement, judge vs human (100 rows) | Value |
|---|---:|
| **κ on meaning, quadratic-weighted** | **0.925** |
| κ on meaning, unweighted | 0.657 |
| κ on "acceptable" (meaning ≥ 4) | 0.899 |
| Exact agreement / within one point | 75% / 98% |
| Mean meaning, human / judge | 3.65 / 3.58 |

The judge is valid for meaning. It is slightly stricter than the human rater: most disagreements are one point lower. The dialect-left question could not be validated: the human found dialect in only 3 of the 100 E2 outputs, the judge in none, so κ is 0 on too few positives.

The validated judge then compared E1 and E2 on 200 other test sentences (40 per city, both systems' outputs shuffled together):

| Judge, 200 test sentences | E1 zero-shot | E2 SFT-LoRA |
|---|---:|---:|
| Mean meaning (1–5) | 3.82 | 3.80 |
| Dialect left | 60.0% | 2.5% |
| **Meaning kept (≥ 4) and written in MSA** | **23.5%** | **62.5%** |

**Meaning preservation is the same for both systems. The gain from SFT is the rewriting into MSA itself.** Zero-shot keeps the meaning mostly by leaving the sentence in dialect: 38% of its outputs are judged faithful but still dialectal. Counting only outputs that are both faithful and in MSA, E2 succeeds 2.7× as often. E2's remaining weakness is meaning drift, as the error analysis also shows.

## Robustness to an unseen dialect (B2)

E2's recipe was trained again on four cities only (36,000 pairs, **Rabat removed**), stopped after epoch 1 with the same schedule, on 2 × T4 with DDP and fp16 (effective batch 16), and tested on the full test split with identical decoding. The four seen cities are the control.

| chrF++ (test) | Cairo | Beirut | Doha | Tunis | **Rabat** | Macro |
|---|---:|---:|---:|---:|---:|---:|
| E1 zero-shot | 30.10 | 24.64 | 28.75 | 20.00 | 23.30 | 25.36 |
| E2, all 5 cities | 41.31 | 39.48 | 41.62 | 36.63 | 38.40 | 39.49 |
| **LODO, no Rabat** | 42.45 | 40.97 | 42.79 | 36.93 | **34.31** | 39.49 |

| Rabat only | chrF++ | BLEU | Dialect words left in output |
|---|---:|---:|---:|
| E1 zero-shot | 23.30 | 3.67 | 17.98% |
| E2, all 5 cities | 38.40 | 17.54 | 0.54% |
| LODO, no Rabat | 34.31 | 12.99 | 0.84% |

**The rewriting skill transfers.** Without a single Rabat training pair, the model keeps **72.9%** of E2's Rabat gain over zero-shot, and it still writes MSA (0.84% dialect residue vs 17.98% zero-shot). **What does not transfer is Rabat's own vocabulary:** BLEU, a word-level metric, falls more than chrF++ (−26% vs −11% relative to E2). The seen cities score slightly higher than E2 (+1.0 on average), so removing Rabat did not hurt them; part of that shift may come from the different hardware and precision, and against it the cost of never seeing Rabat is about 5.1 chrF++.

## Repository structure

```
├── src/dialect_msa/
│   ├── prompts.py       shared chat prompt (zero-shot and SFT)
│   ├── generate.py      batched greedy generation, identical for every system
│   ├── parse.py         output cleaning that never edits the translation
│   ├── metrics.py       BLEU, chrF++, BERTScore, copy and invalid rates, per-city tables
│   ├── predict.py       generation only (zero-shot or with an adapter), saves raw + parsed outputs
│   ├── judge.py         LLM-judge prompt (same rubric as the human), reply parser, Cohen's κ
│   ├── run_judge.py     judge run with an fp16 preflight
│   ├── train_sft.py     SFT-LoRA as a script (fp16, gradient checkpointing, 2-GPU DDP)
│   └── sft_data.py      tokenization with response-only labels, padding
├── notebooks/
│   ├── 01_eda.ipynb                 data preparation, official splits, leakage check, EDA
│   ├── 02_identity_baseline.ipynb   E0
│   ├── 04_lora_from_scratch.ipynb   LoRA implemented from scratch on random tensors
│   ├── 05_smoke_test.ipynb          Qwen3-0.6B pipeline check on a Kaggle T4
│   ├── 06_sft_e2.ipynb              E2 training + per-epoch dev scoring
│   ├── 07_test_eval.ipynb           E1 and E2 on the test split (Kaggle, 2 × T4 in parallel)
│   ├── 08_llm_judge.ipynb           B1: Gemma 4 31B judge on 500 rows (Kaggle)
│   ├── 09_lodo_rab.ipynb            B2: leave-one-dialect-out without Rabat (Kaggle, 2 × T4 DDP)
│   └── 09_lodo_rab_sanity.ipynb     B2: 30-step speed and memory check before the full run
├── scripts/
│   ├── eval_adapter.py              score a saved adapter with the same decoding
│   ├── runpod_setup.sh              pinned environment on a fresh GPU pod
│   ├── runpod_run.sh                headless notebook run (papermill) with auto-stop
│   ├── runpod_eval.sh               preflight on 20 rows, then the full evaluation
│   ├── build_kaggle_kernel.py       bundle the package into a private Kaggle kernel
│   ├── score_test.py                test scores for E0, E1, E2 + a 500-row dev reproduction check
│   ├── error_analysis.py            residue, rare words, over-rewriting, noisy refs (aggregates only)
│   ├── score_judge.py               B1: judge vs human κ, then the judge's E1-vs-E2 comparison
│   └── score_lodo.py                B2: LODO scores per city, Rabat gain kept, Rabat residue
├── tests/                           prompts, parser, metrics, SFT labels, judge (77 tests)
├── results/                         aggregate scores only (no dataset sentences)
├── assets/figures/                  README figures 1–5 (SVG + PNG)
├── report/                          report.typ (Typst source), REPORT.pdf, paper figures, references
└── data/                            not tracked (see Data access)
```

## Reproducing

**1. Environment** ([uv](https://docs.astral.sh/uv/), Python 3.11):

```bash
uv sync
uv run pytest tests/ -q
```

**2. Data.** Download MADAR (see [Data access](#data-access)), put the TSVs in `data/raw/`, and run `notebooks/01_eda.ipynb`. It writes `data/processed/{train,dev,test}.jsonl`.

**3. Baselines.** `notebooks/02_identity_baseline.ipynb` runs E0. E1 ran as private Kaggle kernels (T4) using the same `src/dialect_msa` modules.

**4. Fine-tuning (E2)** on a GPU pod with at least 40 GB of memory, with the repository and data copied to `/workspace/project`:

```bash
bash scripts/runpod_setup.sh
RUN_MODE=sanity bash scripts/runpod_run.sh             # 60 steps: speed and loss sanity check
RUN_MODE=full AUTO_STOP=1 bash scripts/runpod_run.sh   # 2 epochs, scores dev after each epoch
```

**5. Scoring a saved adapter:**

```bash
python scripts/eval_adapter.py --adapter path/to/adapter_epoch1 --out results/e2_eval --rows-per-city 4   # preflight
python scripts/eval_adapter.py --adapter path/to/adapter_epoch1 --out results/e2_eval                     # full dev
```

**6. Test set** (one run). Upload the adapter as a private Kaggle dataset, then:

```bash
python scripts/build_kaggle_kernel.py notebooks/07_test_eval.ipynb madar-test-eval "MADAR Test Eval" \
    --extra-dataset <user>/madar-e2-adapter-epoch1
kaggle kernels push -p kaggle/madar-test-eval          # generation: about 50 min on 2 × T4
python scripts/score_test.py                           # scores + dev reproduction check
python scripts/error_analysis.py --split test
```

**7. Bonuses.** B1: `notebooks/08_llm_judge.ipynb` on Kaggle, then `python scripts/score_judge.py`. B2: `notebooks/09_lodo_rab.ipynb` on Kaggle (about 2 h on 2 × T4: 61 min training, 45 min test generation), then `python scripts/score_lodo.py`.

**8. Report:**

```bash
uv run --no-project --with typst python report/build.py      # report/report.typ -> report/REPORT.pdf
```

The test run used fp16 on a T4, while E2's dev scores came from bf16 on an A40. On the same 500 dev rows, 87% of E2 outputs are identical across the two setups, with the same chrF++ (38.27 vs 38.02). For E1 (fp16 in both), 99.2% are identical.

## Roadmap

- [x] Official splits, leakage check, EDA
- [x] E0 identity and E1 zero-shot baselines (4B and 32B)
- [x] E2 SFT-LoRA on dev
- [x] Test-set evaluation of E0, E1 and E2 (one run, identical decoding)
- [x] Human evaluation of 100 outputs, plus an LLM-as-judge validated against it (Cohen's κ = 0.925)
- [ ] Jais-2-8B with the same pipeline (Arabic-centric vs multilingual)
- [x] Leave-one-dialect-out: generalisation to an unseen dialect (72.9% of the Rabat gain kept)
- [x] Error analysis
- [x] Final report ([`report/REPORT.pdf`](report/REPORT.pdf))

## Known limitations

- **Rare words:** when the model does not know a rare dialect word, it can confidently substitute a wrong MSA word (see Error analysis). Copying is no longer the main failure; meaning drift is.
- **Single reference:** chrF++ against one reference penalises valid paraphrases.
- **Noisy references:** some MADAR references do not match their source sentence, which lowers every system's score equally.
- **Quote escaping:** about 0.8% of pairs keep MADAR's CSV quote escaping (`""`), which the fine-tuned model reproduces. Unescaping would change macro chrF++ by at most 0.05, so all scores use the text as it is.
- **One human rater:** the human evaluation has a single annotator, the author.
- **Contamination:** MADAR has been public since 2018, so it may be part of the base models' pretraining data.

## Data access

This project uses the **MADAR Parallel Corpus** (Corpus-6). Its licence allows internal research and evaluation only and forbids redistribution. **No data, processed splits, model outputs or trained adapters are included in this repository**; the committed results contain aggregate scores only.

To reproduce:

1. Register and download the corpus from [CAMeL Lab](https://camel.abudhabi.nyu.edu/madar-parallel-corpus).
2. Copy `MADAR.corpus.{Cairo,Beirut,Doha,Tunis,Rabat,MSA}.tsv` into `data/raw/`.

## How this was built

Developed with AI coding assistants (Claude Code and OpenAI Codex) for implementation help and code review. Experimental design, data decisions and result checks were done by the author.

## Citation

If you use MADAR, please cite:

```bibtex
@inproceedings{bouamor-etal-2018-madar,
  title     = {The {MADAR} {A}rabic Dialect Corpus and Lexicon},
  author    = {Bouamor, Houda and Habash, Nizar and Salameh, Mohammad and Zaghouani, Wajdi and Rambow, Owen and Abdulrahim, Dana and Obeid, Ossama and Khalifa, Salam and Eryani, Fadhl and Erdmann, Alexander and Oflazer, Kemal},
  booktitle = {Proceedings of the Eleventh International Conference on Language Resources and Evaluation (LREC 2018)},
  year      = {2018},
  address   = {Miyazaki, Japan}
}
```
