# Arabic Dialect-to-MSA Rewriting with Decoder-Only LLMs

Fine-tuning a decoder-only language model to rewrite sentences from five Arabic dialects into Modern Standard Arabic (MSA), keeping the meaning, named entities and register.

> **Status:** 🚧 work in progress. This is the final project for the NLP course at Helwan National University (2026/2027).

---

## The task

Arabic is diglossic: people speak and write online in their city's dialect, while formal text uses MSA. Given a dialect sentence and the name of its city, the model outputs the MSA version only.

| Dialect | Input | Output (MSA) |
|---|---|---|
| Cairo | أنا عايز أروح المطار. | أريد الذهاب إلى المطار. |
| Beirut | وين بدي روح؟ | إلى أين أذهب؟ |

*Examples are illustrative, not taken from the dataset.*

**Dialects:** Cairo, Beirut, Doha, Tunis, Rabat → MSA

## Approach

```
MADAR TSVs ─► align + official splits ─► prompt (chat template) ─► decoder-only LLM ─► parse ─► metrics
                                                                     ▲
                                                     SFT + LoRA (loss on MSA tokens only)
```

| ID | System | Role |
|---|---|---|
| E0 | Identity (output = input) | Baseline |
| E1 | Qwen3-4B-Instruct, zero-shot | Baseline |
| E2 | Qwen3-4B-Instruct + SFT-LoRA | **Main system** |
| E4 | Jais-2-8B-Chat + SFT-LoRA | Arabic-centric vs multilingual comparison |
| E5 | E2 trained without one dialect | Generalisation to an unseen dialect |

- **Training:** supervised fine-tuning with LoRA. The causal-LM loss is computed only on the MSA response tokens; prompt tokens are masked with `-100`.
- **Decoding:** greedy, the same `max_new_tokens` and stop token for every system.
- **Data rules:** dev selects checkpoints and hyperparameters; test is used once, for final reporting.

## Evaluation

| Metric | What it measures |
|---|---|
| sacreBLEU (with signature) | Word n-gram overlap with the MSA reference |
| chrF++ | Character + word n-gram F-score, robust to Arabic morphology |
| BERTScore | Semantic similarity with a multilingual encoder |
| Copy rate | Share of outputs identical to the input (the trivial strategy) |
| Invalid rate | Empty, non-Arabic or repetitive outputs |
| LLM-as-judge | Meaning preservation (1–5) and dialect residue, validated against human labels (Cohen's κ) |

All metrics are reported overall and per dialect.

## Results

> To be filled in after the experiments run. No numbers are reported until they are measured.

| System | BLEU | chrF++ | BERTScore | Copy rate | Invalid |
|---|---|---|---|---|---|
| Identity | TBD | TBD | TBD | TBD | TBD |
| Qwen3-4B zero-shot | TBD | TBD | TBD | TBD | TBD |
| Qwen3-4B + SFT-LoRA | TBD | TBD | TBD | TBD | TBD |

## Repository structure (planned)

```
├── configs/          one .yaml per experiment
├── src/dialect_msa/  data, prompts, training, generation, parsing, metrics, judge
├── scripts/          run scripts for cloud GPUs
├── notebooks/        EDA, metrics playground, LoRA from scratch, error analysis
├── tests/            split leakage, loss masking, output parser
├── results/          aggregate scores and tables (no dataset sentences)
├── reports/          final report and experiment log
├── app/              local Gradio demo
└── data/             not tracked: MADAR files go here
```

## Data access

This project uses the **MADAR Parallel Corpus** (Corpus-6). Its licence allows internal research and evaluation only and forbids redistribution, so **no data, processed splits, model outputs or trained adapters are included in this repository**.

To reproduce:
1. Register and download the corpus from [CAMeL Lab](https://camel.abudhabi.nyu.edu/madar-parallel-corpus).
2. Copy `MADAR.corpus.{Cairo,Beirut,Doha,Tunis,Rabat,MSA}.tsv` into `data/raw/`.

## Tech stack

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · TRL · sacreBLEU · BERTScore

## Citation

If you use MADAR, cite:

```bibtex
@inproceedings{bouamor-etal-2018-madar,
  title     = {The {MADAR} {A}rabic Dialect Corpus and Lexicon},
  author    = {Bouamor, Houda and Habash, Nizar and Salameh, Mohammad and Zaghouani, Wajdi and Rambow, Owen and Abdulrahim, Dana and Obeid, Ossama and Khalifa, Salam and Eryani, Fadhl and Erdmann, Alexander and Oflazer, Kemal},
  booktitle = {Proceedings of the Eleventh International Conference on Language Resources and Evaluation (LREC 2018)},
  year      = {2018},
  address   = {Miyazaki, Japan}
}
```
