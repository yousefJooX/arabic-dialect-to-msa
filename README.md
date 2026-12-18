# Arabic Dialect-to-MSA Rewriting with Decoder-Only LLMs

Fine-tuning a decoder-only LLM to rewrite sentences from five Arabic city dialects into Modern Standard Arabic (MSA) while keeping their meaning, named entities and register.

![Python](https://img.shields.io/badge/python-3.11-blue)
![Transformers](https://img.shields.io/badge/transformers-5.27-orange)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-green)
![Status](https://img.shields.io/badge/status-dev%20results%20ready%2C%20test%20pending-yellow)

> Final project for the NLP course at Helwan National University (2026/2027).

## Key result

On the official MADAR dev split (5 cities × 1,000 sentences), **Qwen3-4B-Instruct with SFT-LoRA reaches 39.26 chrF++**:

- **+13.6** over the same model zero-shot (25.66).
- **+10.2** over a zero-shot model 8× larger, Qwen3-32B (29.10).
- It almost never copies the input (0.04%) and produces no invalid outputs.

| System | BLEU | chrF++ | BERTScore F1 | Copy % | Invalid % |
|---|---:|---:|---:|---:|---:|
| E0 · Identity (output = input) | 2.46 | 21.88 | 76.69 | 100 | 0 |
| E1 · Qwen3-4B-Instruct, zero-shot | 4.56 | 25.66 | 79.52 | 7.20 | 0.02 |
| E1 · Qwen3-32B (NF4), zero-shot | 6.72 | 29.10 | 81.05 | 1.92 | 0 |
| **E2 · Qwen3-4B-Instruct + SFT-LoRA** | **17.66** | **39.26** | **84.57** | **0.04** | **0** |

chrF++ per dialect:

| | Cairo | Beirut | Doha | Tunis | Rabat |
|---|---:|---:|---:|---:|---:|
| E0 · Identity | 24.83 | 21.11 | 24.72 | 18.07 | 20.69 |
| E1 · 4B zero-shot | 30.42 | 25.22 | 29.27 | 20.17 | 23.22 |
| E1 · 32B zero-shot | 34.28 | 28.76 | 32.36 | 23.12 | 27.00 |
| **E2 · 4B + SFT-LoRA** | **40.84** | **39.81** | **41.51** | **36.53** | **37.62** |

<p align="center"><img src="assets/figures/fig1_results.svg" alt="Figure 1: chrF++ per dialect for the four systems" width="100%"></p>

Fine-tuning helps the hardest dialects most: Tunis gains +16.4 chrF++ over 4B zero-shot. The gap between the best and the worst city shrinks from about 10 points to 5.

> [!NOTE]
> These are **dev** scores. Dev was also used to pick the training epoch, so E2's dev score is slightly optimistic. Final numbers will come from a single run on the held-out test split (10,000 pairs).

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

## Repository structure

```
├── src/dialect_msa/
│   ├── prompts.py       shared chat prompt (zero-shot and SFT)
│   ├── generate.py      batched greedy generation, identical for every system
│   ├── parse.py         output cleaning that never edits the translation
│   ├── metrics.py       BLEU, chrF++, BERTScore, copy and invalid rates, per-city tables
│   └── sft_data.py      tokenization with response-only labels, padding
├── notebooks/
│   ├── 01_eda.ipynb                 data preparation, official splits, leakage check, EDA
│   ├── 02_identity_baseline.ipynb   E0
│   ├── 04_lora_from_scratch.ipynb   LoRA implemented from scratch on random tensors
│   ├── 05_smoke_test.ipynb          Qwen3-0.6B pipeline check on a Kaggle T4
│   └── 06_sft_e2.ipynb              E2 training + per-epoch dev scoring
├── scripts/
│   ├── eval_adapter.py              score a saved adapter with the same decoding
│   ├── runpod_setup.sh              pinned environment on a fresh GPU pod
│   ├── runpod_run.sh                headless notebook run (papermill) with auto-stop
│   ├── runpod_eval.sh               preflight on 20 rows, then the full evaluation
│   └── build_kaggle_kernel.py       bundle the package into a private Kaggle kernel
├── tests/                           prompts, parser, metrics, SFT labels (66 tests)
├── results/                         aggregate scores only (no dataset sentences)
├── assets/figures/                  figures 1–4 (SVG + PNG)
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

## Roadmap

- [x] Official splits, leakage check, EDA
- [x] E0 identity and E1 zero-shot baselines (4B and 32B)
- [x] E2 SFT-LoRA on dev
- [ ] Test-set evaluation of E0, E1 and E2 (one run, identical decoding)
- [ ] Human evaluation of 100 outputs, plus an LLM-as-judge validated against it (Cohen's κ)
- [ ] Jais-2-8B with the same pipeline (Arabic-centric vs multilingual)
- [ ] Leave-one-dialect-out: generalisation to an unseen dialect
- [ ] Error analysis and final report

## Known limitations

- **Rare words:** when the model does not know a rare dialect word, it can confidently substitute a wrong MSA word. Copying is no longer the main failure; meaning drift is.
- **Noisy references:** some MADAR references do not match their source sentence, which lowers every system's score equally.
- **Quote escaping:** about 0.8% of pairs keep MADAR's CSV quote escaping (`""`), which the fine-tuned model reproduces. This will be handled before the test evaluation.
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
