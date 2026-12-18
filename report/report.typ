// NLP Project 5 report. Build: uv run --no-project --with typst python report/build.py
// No MADAR sentence appears in this file (examples are English glosses).

// ---------- design tokens ----------
#let ink = rgb("#191919")
#let ink2 = rgb("#5f6368")
#let rule = rgb("#c8ccd2")
#let accent = rgb("#1d5fa6")
#let accent-soft = rgb("#e8f0fa")
#let c-e0 = rgb("#257de0")
#let c-e1 = rgb("#f47230")
#let c-e2 = rgb("#00b894")
#let e2-soft = rgb("#e6f7f2")
#let frozen = rgb("#eceff3")
#let frozen-edge = rgb("#9aa3ad")
#let train = rgb("#257de0")
#let train-fill = rgb("#dbe9fa")
#let todo-fill = rgb("#fff4d6")
#let todo-edge = rgb("#e0a800")

#let short-title = "Dialect-to-MSA Rewriting with a Fine-Tuned Decoder-Only LLM"

#set document(title: "Arabic Dialect-to-MSA Rewriting with a Fine-Tuned Decoder-Only LLM",
              author: "Yousef (Joox)")
#set page(
  paper: "a4",
  margin: (x: 1.75cm, top: 2.0cm, bottom: 1.9cm),
  columns: 2,
  header: context {
    if counter(page).get().first() > 1 {
      set text(8pt, fill: ink2)
      grid(columns: (1fr, auto), short-title, [NLP Project 5 · Helwan National University])
      v(-4pt)
      line(length: 100%, stroke: 0.4pt + rule)
    }
  },
  footer: context {
    set text(8pt, fill: ink2)
    align(center, counter(page).display("1"))
  },
)
#set columns(gutter: 0.62cm)
#set text(font: ("Liberation Serif", "IBM Plex Sans Arabic"), size: 10pt, fill: ink, lang: "en")
#set par(justify: true, leading: 0.56em, spacing: 0.9em)
#show raw: set text(font: "DejaVu Sans Mono", size: 0.84em)
#show link: set text(fill: accent)
#show "chrF++": it => box(it)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.55em)
  block(below: 0.6em, text(11.5pt, weight: "bold")[
    #if it.numbering != none { text(fill: accent, counter(heading).display()) ; h(0.5em) }
    #it.body
  ])
}
#show heading.where(level: 2): it => {
  v(0.25em)
  block(below: 0.5em, text(10pt, weight: "bold")[
    #if it.numbering != none { text(fill: accent, counter(heading).display()) ; h(0.45em) }
    #it.body
  ])
}

#set figure(gap: 0.7em)
#show figure.caption: it => {
  set text(8.8pt)
  set par(justify: true)
  [*#it.supplement #context it.counter.display(it.numbering).* #it.body]
}
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: none, inset: (x: 4pt, y: 2.6pt))
#show table: set text(9pt)
#show table: set par(justify: false)
#show figure: set par(justify: false)
#set list(indent: 0.4em, spacing: 0.55em)
#set enum(indent: 0.4em, spacing: 0.55em)
#set footnote.entry(separator: line(length: 30%, stroke: 0.4pt + rule))
#show footnote.entry: set text(8pt)

// ---------- helpers ----------
#let top-rule = table.hline(stroke: 0.9pt + ink)
#let mid-rule = table.hline(stroke: 0.5pt + ink)
#let bot-rule = table.hline(stroke: 0.9pt + ink)
#let swatch(c) = box(width: 6.5pt, height: 6.5pt, radius: 1.5pt, fill: c, baseline: 0.5pt)
#let small(body) = text(8.6pt, body)
#let gray(body) = text(fill: ink2, body)
#let ar(body) = text(font: "IBM Plex Sans Arabic", dir: rtl, lang: "ar", size: 0.92em, body)
#let callout(title, body, fill: accent-soft, edge: accent) = block(
  width: 100%, breakable: false, fill: fill, stroke: (left: 2.2pt + edge), inset: (x: 8pt, y: 6pt), radius: (right: 3pt),
  [#text(weight: "bold", fill: edge.darken(25%), title) #h(0.3em) #body])
#let stat(big, label, sub, color: accent) = block(
  width: 100%, fill: white, stroke: 0.6pt + rule, radius: 4pt, inset: (x: 7pt, y: 7pt),
  [
    #set par(justify: false)
    #text(19pt, weight: "bold", fill: color, big) \
    #v(-2pt)
    #text(8.6pt, weight: "bold", label) \
    #text(7.8pt, fill: ink2, sub)
  ])

// =====================================================================
// Title block (full width)
// =====================================================================
#place(top + center, scope: "parent", float: true, clearance: 1.4em)[
  #align(center)[
    #text(8.5pt, fill: accent, weight: "bold", tracking: 0.08em)[NLP FINAL PROJECT · PROJECT 5 · DECODER-ONLY]
    #v(0.35em)
    #text(17.5pt, weight: "bold")[Arabic Dialect-to-MSA Rewriting \ with a Fine-Tuned Decoder-Only LLM]
    #v(0.55em)
    #text(11pt)[Yousef ("Joox")] \
    #text(9pt, fill: ink2)[Faculty of Computers and Information Technology, Helwan National University · 2026/2027 \
      Solo project, approved by the course instructor · Code: `github.com/yousefJooX/arabic-dialect-to-msa`]
  ]
  #v(0.9em)
  #grid(columns: (1fr,) * 4, gutter: 7pt,
    stat("39.5", "chrF++ on test (E2)", "+14.1 over the same model zero-shot", color: c-e2.darken(15%)),
    stat("62.5%", "faithful and MSA", "vs 23.5% zero-shot (validated judge)"),
    stat("0.925", "judge–human κ (quadratic)", "Gemma 4 31B vs 100 human ratings"),
    stat("73%", "of the gain on an unseen dialect", "Rabat never seen in fine-tuning (B2)", color: ink),
  )
  #v(0.8em)
  #block(width: 100%, inset: (x: 1.2cm))[
    #set align(left)
    #set par(justify: true)
    #set text(9.4pt)
    #align(center, text(10pt, weight: "bold")[Abstract])
    #v(-0.2em)
    We rewrite sentences from five Arabic city dialects (Cairo, Beirut, Doha, Tunis, Rabat) into Modern
    Standard Arabic (MSA). The submitted system is the decoder-only *Qwen3-4B-Instruct-2507*, adapted by
    supervised fine-tuning with LoRA on the 45k training pairs of MADAR Corpus-6, with the loss on the MSA
    tokens only. On the official test split (10,000 pairs) it reaches *39.49 chrF++*, against 25.36 for
    the same model zero-shot and 21.74 for copying the input; the largest gains are on the Maghrebi dialects,
    which are furthest from MSA. A small human evaluation validates an LLM judge (quadratic κ = 0.925), which
    then shows *what* the gain consists of: meaning preservation is unchanged (3.80 vs 3.82 out of 5), but the
    share of outputs that are both faithful and actually in MSA rises from 23.5% to 62.5%. Error analysis
    identifies confident substitution of rare content words as the main remaining failure. Finally, a
    leave-one-dialect-out run shows that the skill transfers: trained without any Rabat data, the model keeps
    73% of the Rabat gain and still writes MSA, losing mainly Rabat-specific vocabulary.
  ]
  #v(0.3em)
  #line(length: 100%, stroke: 0.5pt + rule)
]

// =====================================================================
= Introduction
// =====================================================================
Arabic speakers write and speak regional dialects that differ from Modern Standard Arabic (MSA) in
vocabulary, morphology and function words, while most Arabic NLP tools, and most written Arabic, assume
MSA. Rewriting a dialect sentence into MSA is therefore a useful normalisation step, and a natural
generation task for a decoder-only language model: the model reads an instruction and the dialect sentence,
and continues with the MSA rewrite.

This report follows the course's decoder-only rules: the submitted system is a causal LM adapted by
supervised fine-tuning (SFT), the unadapted model is reported as a baseline, decoding is identical for
every system, and degenerate outputs are counted. Our contributions are:

- *A reproducible SFT-LoRA system* (E2) on Qwen3-4B-Instruct that improves macro chrF++ by +14.1 over the
  same model zero-shot (E1) on the held-out test set, with the largest gains on Tunis and Rabat (§4–5).
- *An error analysis* that separates the two systems' failure modes: dialect residue for zero-shot, and
  rare-word substitution for SFT (§7).
- *B1:* a human evaluation of 100 outputs used to *validate* an LLM judge before using it, and a judge-based
  comparison showing that SFT does not preserve meaning better, it produces MSA where zero-shot does not (§8).
- *B2:* a leave-one-dialect-out experiment: with Rabat removed from training, 73% of the Rabat gain
  survives, and the lost points are lexical, not leftover dialect (§9).

#callout("Rubric map.")[
  #small[Task setup and data §3 · Model and adaptation §4 · Quantitative evaluation §5 ·
  Reproducibility §6 · Error analysis and individual error §7 · B1 improved evaluation §8 ·
  B2 robustness §9 · Contamination and limitations §10.]
]

// =====================================================================
= Related work
// =====================================================================
*Parallel dialect data.* The MADAR corpus #cite(<bouamor2018madar>) translates travel-domain sentences
into 25 city dialects, aligned with MSA and English; its *Corpus-6* subset covers five cities plus MSA with
official splits, and is the standard resource for city-level dialect-to-MSA rewriting.

*Shared tasks.* Dialect-to-MSA translation was run as a shared task in NADI 2024 (Subtask 3,
four dialects to MSA, with MADAR suggested as training data) #cite(<abdulmageed2024nadi>) and in OSACT 2024
Task 2, which covered five dialect groups with only about 1k fine-tuning pairs. Both found the task hard;
in one OSACT system study, prompting GPT-3.5 clearly outperformed AraT5 and NLLB fine-tuned on MADAR
#cite(<atwany2024osact>), which leaves open whether an _open decoder-only_ LLM fine-tuned on MADAR
closes that gap.

*Fine-tuning LLMs for the task.* #cite(<alabdullah2025advancing>, form: "prose") compare prompting with
parameter-efficient fine-tuning of open LLMs for Levantine, Egyptian and Gulf dialects and find that
fine-tuned mid-size models can match or beat zero-shot prompting of much larger ones. Their data and
dialects differ from ours, so scores are not directly comparable; our results point the same way (a
fine-tuned 4B model beats a zero-shot 32B model by 10 chrF++ on dev, §4.4).

*Evaluation.* We use BLEU #cite(<papineni2002bleu>) and chrF++ #cite(<popovic2017chrf>) through
sacreBLEU #cite(<post2018sacrebleu>), and BERTScore #cite(<zhang2020bertscore>). LLM-as-a-judge
#cite(<zheng2023judge>) is increasingly used for generation quality; we follow the practice of validating
the judge against human labels, with weighted κ #cite(<cohen1968weighted>), before trusting it.

// =====================================================================
= Task setup, data and compliance
// =====================================================================
== Prompt and output format
One prompt builder (`src/dialect_msa/prompts.py`) serves every system and is rendered with the model's own
chat template (Fig. #ref(<fig-prompt>, supplement: none)). The expected output is the MSA sentence only.
Training targets are the raw MADAR MSA references followed by EOS.

#figure(
  block(width: 100%, stroke: 0.6pt + rule, radius: 3pt, inset: 7pt, fill: rgb("#fafbfc"))[
    #set text(8.6pt)
    #set par(justify: false)
    #grid(columns: (auto, 1fr), column-gutter: 6pt, row-gutter: 6pt,
      text(fill: ink2, weight: "bold")[system],
      [#align(right, ar[حوّل الجملة من اللهجة العربية إلى الفصحى. أخرج الجملة فقط.])
       #gray[_"Rewrite the sentence from Arabic dialect into MSA. Output the sentence only."_]],
      text(fill: ink2, weight: "bold")[user],
      [#align(right, ar[اللهجة: «اسم المدينة» \ الجملة: «الجملة باللهجة»])
       #gray[_Dialect: ‹city name in Arabic› / Sentence: ‹dialect sentence›_]],
      text(fill: c-e2.darken(25%), weight: "bold")[assistant],
      [#gray[‹MSA sentence› ] `<|im_end|>` #gray[ (target in SFT; generated at test time)]],
    )
  ],
  kind: image,
  caption: [The shared prompt, identical for zero-shot (E1) and fine-tuned (E2) systems.],
) <fig-prompt>

== Dataset, splits and leakage
*Data.* MADAR Parallel Corpus, Corpus-6, v1.1 #cite(<bouamor2018madar>): all five city dialects, which
cover Egyptian (CAI), Levantine (BEI), Gulf (DOH) and two Maghrebi (TUN, RAB) varieties. Every dialect row
is joined to its MSA row on the shared sentence ID.

#figure(
  table(columns: (auto, auto, auto, 1fr),
    align: (left, right, right, left),
    top-rule,
    table.header([*Split*], [*Per city*], [*5 cities*], [*Use*]),
    mid-rule,
    [train], [9,000], [45,000], [SFT only],
    [dev], [1,000], [5,000], [epoch selection, all decisions],
    [test], [2,000], [10,000], [final numbers, used once],
    bot-rule,
  ),
  caption: [MADAR Corpus-6 splits, used exactly as released.],
) <tab-splits>

*Leakage.* No sentence ID appears in two splits (checked). A text-level check finds 144 test dialect inputs
(1.44%) that also occur as strings in train: short, common travel phrases such as greetings. The official
split was kept and the overlap is reported: E2 scores 41.9 chrF++ on these rows and 39.7 on the rest.

*Licence.* MADAR was obtained by registration; its terms allow research use and forbid redistribution.
The repository and this report therefore contain *no MADAR sentences, splits, outputs or adapters*;
examples are English glosses, and data lives only in git-ignored folders and private Kaggle datasets.

== Data quirks and decisions
- _CSV quote escaping._ 0.8% of pairs keep MADAR's CSV escaping (doubled quotes). All quotes follow this
  one pattern; unescaping both hypotheses and references changes macro chrF++ by at most +0.05 for any
  system and never changes the ranking, so text is scored as released.
- _Possibly misaligned references._ 0.65% of training pairs have a reference/source length ratio above 3
  or below 1/3. They were kept and are analysed in §7.

// =====================================================================
= Model choice and adaptation
// =====================================================================
#figure(
  placement: top, scope: "parent",
  {
    set text(8.4pt)
    let bx(title, fill: frozen, edge: frozen-edge) = rect(width: 100%, height: 46pt, radius: 3pt,
      fill: fill, stroke: 0.7pt + edge, align(center + horizon, text(9pt, weight: "bold", title)))
    let note(body) = align(center, text(7.8pt, fill: ink2, body))
    let arr = align(center + horizon, text(12pt, fill: ink2)[→])
    let model = rect(width: 100%, height: 46pt, radius: 3pt, stroke: (paint: ink2, thickness: 0.7pt, dash: "dashed"),
      inset: 2.5pt, stack(spacing: 2.5pt,
        rect(width: 100%, height: 18pt, radius: 2pt, fill: frozen, stroke: 0.6pt + frozen-edge,
          align(center + horizon, text(7.4pt)[Qwen3-4B-Instruct (frozen)])),
        rect(width: 100%, height: 18pt, radius: 2pt, fill: train-fill, stroke: 0.8pt + train,
          align(center + horizon, text(7.4pt)[LoRA $r = 16$ · 0.81%])),
      ))
    grid(columns: (1fr, 12pt, 1fr, 12pt, 1.55fr, 12pt, 1fr, 12pt, 1fr, 12pt, 1.1fr),
      row-gutter: 4pt,
      bx[MADAR \ Corpus-6], arr, bx[Chat \ prompt], arr, model, arr, bx[Greedy \ decoding], arr,
      bx[Output \ parser], arr, bx[Metrics],
      note[5 cities → MSA \ 45k / 5k / 10k], [], note[city + dialect sentence \ shared by all systems], [],
      note[E1: adapter off (zero-shot) \ E2: adapter on (SFT-LoRA)], [], note[max 96 new tokens \ stop at EOS], [],
      note[strips labels / quotes \ never edits the answer], [], note[chrF++ · BLEU \ BERTScore · copy % \ invalid % · per city],
    )
  },
  caption: [System overview. Every system shares the prompt, decoding, parser and metrics; only the LoRA
    adapter differs between E1 and E2.],
) <fig-pipeline>

== Model card
#figure(
  table(columns: (auto, 1fr), align: (left, left),
    top-rule,
    [*Model*], [Qwen3-4B-Instruct-2507 #cite(<qwen3>) \ #small[`Qwen/Qwen3-4B-Instruct-2507`, rev. `cdbee75f`]],
    [*Type*], [decoder-only causal LM, instruction-tuned, 4.0B parameters, no thinking mode],
    [*Licence*], [Apache-2.0],
    [*Adaptation*], [SFT with LoRA #cite(<hu2022lora>) (option A), loss on response tokens only],
    [*Quantisation*], [none: bf16 training, fp16 test inference on T4],
    [*Tuned on MADAR?*], [no, as far as is known],
    bot-rule,
  ),
  caption: [Declared model and method.],
) <tab-card>

*Why this model.* It is decoder-only with strong multilingual and Arabic coverage, small enough to
fine-tune on one GPU and to run on free Kaggle T4s, and its tokenizer handles Arabic efficiently (a full
training example averages 76.5 tokens, prompt included). Because it is instruction-tuned, the zero-shot
baseline E1 is meaningful.

== Training objective and configuration
Causal-LM cross-entropy on `prompt + MSA reference + EOS`. Every prompt token gets label −100, so only the
answer and the EOS token carry loss (Fig. #ref(<fig-lora>, supplement: none)b; `sft_data.py`, unit-tested);
keeping EOS in the loss teaches the model to stop.

#figure(
  {
    set text(8pt)
    let tok(t, kind) = rect(width: 100%, height: 15pt, radius: 2pt, inset: 1pt,
      fill: if kind == "p" { frozen } else { train-fill },
      stroke: 0.6pt + (if kind == "p" { frozen-edge } else { train }),
      align(center + horizon, text(6.8pt, t)))
    let lab(kind) = rect(width: 100%, height: 13pt, radius: 2pt, inset: 1pt,
      fill: if kind == "p" { rgb("#d9d9d9") } else { train }, stroke: none,
      align(center + horizon, text(6.6pt, fill: if kind == "p" { ink2 } else { white },
        if kind == "p" { [−100] } else { [token] })))
    let toks = (("sys", "p"), ("user", "p"), ("city", "p"), ("dialect", "p"), ("asst", "p"),
                ("MSA₁", "a"), ("MSA₂", "a"), ("…", "a"), ("EOS", "a"))
    stack(spacing: 9pt,
      // (a) LoRA
      block(width: 100%)[
        #grid(columns: (1fr, auto, 0.85fr, 0.85fr, 2.1fr), column-gutter: 4pt, align: horizon,
          rect(width: 100%, height: 28pt, radius: 2pt, fill: frozen, stroke: 0.6pt + frozen-edge,
            align(center + horizon)[$W_0$ (frozen) \ #text(7pt)[$d times k$]]),
          [+],
          rect(width: 100%, height: 28pt, radius: 2pt, fill: train-fill, stroke: 0.8pt + train,
            align(center + horizon)[$B$ \ #text(6.8pt)[$d times r$, init 0]]),
          rect(width: 100%, height: 28pt, radius: 2pt, fill: train-fill, stroke: 0.8pt + train,
            align(center + horizon)[$A$ \ #text(6.8pt)[$r times k$, Gaussian]]),
          rect(width: 100%, height: 28pt, radius: 3pt, stroke: 0.6pt + ink2, fill: white,
            align(center + horizon, text(9pt)[$h = W_0 x + alpha / r thin B A x$])),
        )
        #v(-1pt)
        #align(center, text(7.4pt, fill: ink2)[(a) LoRA, $r = 16$, $alpha = 32$, on q, k, v, o, gate, up, down])
      ],
      // (b) labels
      block(width: 100%)[
        #grid(columns: (auto,) + (1fr,) * 9, column-gutter: 1.5pt, row-gutter: 3pt, align: horizon,
          text(6.8pt, fill: ink2)[ids], ..toks.map(t => tok(t.at(0), t.at(1))),
          text(6.8pt, fill: ink2)[labels], ..toks.map(t => lab(t.at(1))),
        )
        #v(-1pt)
        #align(center, text(7.4pt, fill: ink2)[(b) prompt: ignored by the loss #h(0.6em)│#h(0.6em) answer + EOS: cross-entropy])
      ],
    )
  },
  caption: [Fine-tuning setup. (a) Only the low-rank matrices $A$ and $B$ are trained. (b) Response-only
    loss: prompt tokens are masked with −100, and EOS stays in the loss.],
) <fig-lora>

#figure(
  table(columns: (auto, 1fr), align: (left, left),
    top-rule,
    [LoRA], [$r = 16$, $alpha = 32$, dropout 0.05, 7 projections],
    [Trainable], [33,030,144 parameters (0.81%)],
    [Optimiser], [AdamW, lr $10^(-4)$, 100 warmup steps, linear decay],
    [Batch], [8 × 2 accumulation = 16; length-grouped],
    [Epochs], [2, dev scored after each],
    [Precision], [bf16 (1× A40 48 GB)],
    [Tokens / epoch], [3.44M (0.71M answer tokens); max 273],
    [Seed], [42],
    bot-rule,
  ),
  caption: [E2 training configuration.],
) <tab-train>

== Use of validation data
After each epoch the adapter was saved and scored on the full dev set. Dev chrF++ was *39.26 after
epoch 1* and *38.53 after epoch 2* while training loss kept falling (0.75 → 0.41): mild overfitting
(Fig. #ref(<fig-dyn>, supplement: none)). *Epoch 1 was selected on dev*; test was not involved. Its test
score (39.49) is in line with its dev score, so selection did not overfit dev.

== Checks before full training and size baseline
In order: LoRA re-implemented from scratch on random tensors; an end-to-end smoke test with Qwen3-0.6B on
a T4; a 60-step sanity run of the 4B model (loss 3.60 → 1.81, dev chrF++ 23.7 → 30.1 on 100 rows); and a
label check that the supervised tokens decode exactly to the reference plus EOS. A *Qwen3-32B zero-shot*
run on dev scores 29.10 chrF++: size alone does not solve the task, and the fine-tuned 4B model beats it by
10 points.

#figure(
  placement: top, scope: "parent",
  image("figures/fig4_dynamics.svg", width: 100%),
  caption: [Training dynamics of E2. (a) Loss on answer tokens keeps falling in epoch 2. (b) Dev chrF++
    drops slightly (39.26 → 38.53), so epoch 1 is selected; dashed lines are dev baselines, including a
    zero-shot model 8× larger.],
) <fig-dyn>

// =====================================================================
= Quantitative evaluation
// =====================================================================
== Metrics, decoding and parsing
All metrics come from one module (`metrics.py`) and are applied identically to every system, per city and
as a macro average over the five cities:

- *chrF++* (primary) #cite(<popovic2017chrf>) and *BLEU* #cite(<papineni2002bleu>) via sacreBLEU 2.6.0
  #cite(<post2018sacrebleu>) on raw text, with signatures \
  #small[`nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no` and `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp`.]
- *BERTScore F1* #cite(<zhang2020bertscore>) with `bert-base-multilingual-cased`, layer 9, no rescaling.
- *Copy rate*: outputs identical to the input. *Invalid rate*: empty, no Arabic letter, or ≥ 6 words with
  under half unique. Invalid outputs stay in every metric's denominator.

A normalised diagnostic variant (no diacritics or tatweel, unified alef/yaa/taa marbuta) is also computed
and changes no conclusion.

*Decoding*, identical for E1 and E2: greedy, `max_new_tokens = 96` (the 99th-percentile reference is 22
words), stop at the template's EOS, batch 16, fp16 on a Tesla T4. The longest training example is 273
tokens, so *no input is truncated*; only 0.05% (E1) and 0.01% (E2) of test outputs reach the limit.

*Parsing.* One deterministic parser (`parse.py`, 16 unit tests) picks the answer line and strips wrapping
quotes, bold and known labels such as "MSA:". It never edits the sentence itself.

== Main results
#figure(
  table(columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    top-rule,
    table.header([*System*], [*chrF++*], [*BLEU*], [*BERTSc.*], [*Copy*], [*Inv.*]),
    mid-rule,
    [#swatch(c-e0) E0 identity], [21.74], [2.82], [76.64], [100], [0.01],
    [#swatch(c-e1) E1 zero-shot], [25.36], [4.75], [79.24], [7.81], [0.03],
    table.cell(fill: e2-soft)[#swatch(c-e2) *E2 SFT-LoRA*], table.cell(fill: e2-soft)[*39.49*],
    table.cell(fill: e2-soft)[*18.35*], table.cell(fill: e2-soft)[*84.50*], table.cell(fill: e2-soft)[*0.01*],
    table.cell(fill: e2-soft)[0.05],
    bot-rule,
  ),
  caption: [Macro-averaged test results (one run, identical decoding). Copy and invalid rates in %.
    E1 is the unadapted baseline; E2 is the submitted system.],
) <tab-main>

SFT adds *+14.1 chrF++* over the same model zero-shot and *+17.8* over copying the input; BLEU almost
quadruples. Per dialect (Table #ref(<tab-city>, supplement: none), Fig. #ref(<fig-results>, supplement: none)):

#figure(
  table(columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    top-rule,
    table.header([*chrF++*], [*CAI*], [*BEI*], [*DOH*], [*TUN*], [*RAB*], [*Macro*]),
    mid-rule,
    [E0], [24.39], [20.59], [24.60], [18.18], [20.93], [21.74],
    [E1], [30.10], [24.64], [28.75], [20.00], [23.30], [25.36],
    ..([*E2*], [*41.31*], [*39.48*], [*41.62*], [*36.63*], [*38.40*], [*39.49*]).map(c => table.cell(fill: e2-soft, c)),
    table.hline(stroke: 0.4pt + rule),
    [#gray[E2 − E1]], [#gray[+11.2]], [#gray[+14.8]], [#gray[+12.9]], [*+16.6*], [*+15.1*], [#gray[+14.1]],
    bot-rule,
  ),
  caption: [Test chrF++ per dialect. SFT helps the two Maghrebi dialects most.],
) <tab-city>

#figure(
  placement: top, scope: "parent",
  image("figures/fig1_results.svg", width: 92%),
  caption: [chrF++ on the held-out MADAR test split (2,000 sentences per city). SFT-LoRA lifts every
    dialect; the best–worst city spread shrinks from 10.1 points (E1) to 5.0 (E2).],
) <fig-results>

== Degenerate outputs
E1 has 3 outputs with no Arabic letters (0.03%) and copies 7.81% of inputs unchanged (13.25% for Tunis).
E2 has 5 repetitive outputs (0.05%) and 1 copy. Mean output length is 5.9 words for E1, 7.7 for E2 and 8.0
for references: *E1 under-generates* (0.76 of the reference length) while E2 matches it (0.99).

== Discussion per dialect
- *Identity overlap differs by dialect.* Cairo and Doha already share ≈ 24 chrF++ with MSA, Tunis only 18;
  the Maghrebi dialects are furthest from MSA.
- *Zero-shot helps least where it is most needed:* +5.7 over identity for Cairo but +1.8 for Tunis and
  +2.4 for Rabat, where it also copies most. It handles high-resource dialects and fails on Maghrebi ones.
- *SFT helps the hardest dialects most:* Tunis +16.6 and Rabat +15.1 over zero-shot, against Cairo +11.2.
  Tunis remains the hardest dialect for every system.

== Reproduction check
E2's dev scores came from bf16 on an A40 and its test run from fp16 on a T4. On the same 500 dev rows,
87.0% of E2 outputs are identical across the two setups, with the same chrF++ (38.27 vs 38.02); for E1
(fp16 in both) 99.2% are identical. Training was also re-run from scratch and reproduced the epoch-1 dev
score exactly (39.26).

// =====================================================================
= Reproducibility and compute
// =====================================================================
#figure(
  table(columns: (1fr, auto, auto), align: (left, left, right),
    top-rule,
    table.header([*Run*], [*Hardware*], [*Time*]),
    mid-rule,
    [E2 training, 2 epochs + dev], [1× A40 48 GB], [72.6 min],
    [Test generation, E1 ∥ E2], [2× T4 16 GB], [28 / 45 min],
    [LLM judge, 500 rows (NF4)], [2× T4 16 GB], [96 min],
    [B2 training, 1 epoch, DDP], [2× T4 16 GB], [61 min],
    [B2 test generation, cities split], [2× T4 16 GB], [27 / 18 min],
    bot-rule,
  ),
  caption: [Compute. Peak memory: 30.0 GB (E2 training, A40) and 10.7 GB per GPU (B2 training, T4;
    750 tokens/s).],
) <tab-compute>

- *Seeds:* 42 for training, data sampling, the human-evaluation sample and the judge sample. Decoding is
  greedy, hence deterministic up to GPU numerics.
- *Libraries:* training used torch 2.8.0+cu128, transformers 5.27.1, peft 0.22.0; test inference and the
  judge used torch 2.11.0+cu130 with the same transformers and peft, and bitsandbytes 0.51.0; scoring used
  sacrebleu 2.6.0 and bert-score 0.3.13. The local environment is pinned in `uv.lock`.
- *Code:* a small tested package `src/dialect_msa/` (prompts, generation, parser, metrics, SFT data,
  prediction, judge, training; 77 unit tests) and numbered notebooks 01–09. Every command is in the README;
  aggregate results are in `results/`.
- *Engineering issues fixed:* transformers 5 fetches hub kernels by default, which crashed model loading
  and then BERTScore's encoder (fixed with `USE_HUB_KERNELS=NO`); bert-score 0.3.13 crashes on an empty
  hypothesis under transformers 5 (such hypotheses now get F1 = 0, with a test).

// =====================================================================
= Error analysis
// =====================================================================
`scripts/error_analysis.py` compares E1 and E2 sentence by sentence on the test set; every pattern below
also appears on dev.

#figure(
  table(columns: (1fr, auto, auto), align: (left, right, right),
    top-rule,
    table.header([*Finding (test)*], [*E1*], [*E2*]),
    mid-rule,
    [Output words that are dialect-only#footnote[Seen in training inputs but never in training references.
      For E2 this is an upper bound: most remaining hits are MSA words missing from the references.]],
      [14.25%], [0.63%],
    [Sentences with at least one such word], [49.2%], [3.8%],
    [Ref. words recovered, seen 50+ times in train], [31.3%], [59.9%],
    [Ref. words recovered, never seen in train], [*11.1%*], [*9.0%*],
    [chrF++, input has an unseen word], [24.5], [35.1],
    [chrF++, input already near MSA (n = 228)], [*70.4*], [*68.5*],
    [E2 beats / ties / loses to E1], table.cell(colspan: 2, align: right)[75.5 / 6.8 / 17.7%],
    bot-rule,
  ),
  caption: [Sentence-level comparison on the test split. Bold pairs are the cases where zero-shot wins.],
) <tab-errors>

+ *Dialect residue (E1's main error).* Zero-shot leaves about one word in seven in dialect, worst for Tunis
  (20%) and Rabat (18%): typical function words such as the Maghrebi words for "please", "going to" and the
  possessive marker, Levantine "where", Egyptian "only". SFT removes almost all of them.
+ *Rare-word substitution (E2's main error).* For words never seen in training, E2 recovers _fewer_
  reference words than zero-shot (9.0% vs 11.1%) and instead writes a frequent training word
  (Fig. #ref(<fig-errors>, supplement: none)a). Glossed examples from the human evaluation: _fork → room
  key_, _engine → brakes_, _knife → key_, _glass → fish_, _low-calorie → not allowed_.
+ *Hallucination on some short inputs,* e.g. a two-word wish ("sweet dreams") became an unrelated birthday
  greeting. Short inputs are not systematically worse (1–3 words: 38.6 vs 39.8–40.7), so these are isolated.
+ *Over-rewriting.* When the input is already almost MSA, zero-shot keeps it and wins (70.4 vs 68.5,
  Fig. #ref(<fig-errors>, supplement: none)b); E2 rewrites into MADAR's preferred phrasing anyway.
+ *Single-reference penalty.* Many E2 "losses" are valid paraphrases (_half an hour → thirty minutes_,
  _gate → entrance_) that chrF++ against one reference counts as errors; §8 measures meaning directly.
+ *Noisy references.* On the 86 pairs with a suspicious length ratio both systems score far lower
  (E1 9.2, E2 16.6).
+ *Rare degenerate outputs.* 0.27% of E2 outputs contain foreign-script letters (one replaced "palace" with
  the Russian word); E1 0.6%.

#figure(
  placement: top, scope: "parent",
  image("figures/fig5_errors.svg", width: 100%),
  caption: [Error analysis on the test split (10,000 sentences). (a) Share of reference words that appear in
    the output, by how often the word occurs in training references: SFT learns the frequent vocabulary but
    not unseen words. (b) Mean sentence chrF++ by how close the input already is to MSA: zero-shot wins only
    on near-MSA inputs.],
) <fig-errors>

== Individual: a concrete error I encountered
#block(width: 100%, fill: todo-fill, stroke: (left: 2.2pt + todo-edge), inset: (x: 8pt, y: 6pt),
  radius: (right: 3pt))[
  #text(8.4pt, weight: "bold", fill: todo-edge.darken(30%))[DRAFT · the author must rewrite this paragraph
    in his own words before submission; the facts come from his ratings.]
  #v(0.2em)
  While rating 100 E2 test outputs by hand, the error I found most often was *meaning drift through
  content-word substitution*: in about 25 of my 62 notes, E2 produced fluent, correct MSA but replaced a
  noun or verb with a different, more frequent one (_fork → room key_, _engine → brakes_, _the weather → the
  terrain_). These outputs look perfect to anyone who does not read the source, which makes this error more
  dangerous than leftover dialect. The error analysis explains it: for reference words never seen in
  training, the fine-tuned model recovers fewer words than the zero-shot model, because SFT teaches it
  MADAR's frequent vocabulary and it falls back on that vocabulary when unsure. A fix needs more lexical
  coverage (more diverse data, or a dialect lexicon in the prompt), not more epochs: epoch 2 already
  overfitted.
]

// =====================================================================
= B1: Human evaluation and a validated LLM judge
// =====================================================================
*Human evaluation.* The author rated 100 E2 test outputs (20 per city, seed 42) on *meaning* (1–5: is the
meaning of the dialect input kept? a valid paraphrase keeps full credit) and *dialect_left* (0/1). Mean
meaning was 3.65; 56% of outputs were acceptable (≥ 4) and 3% still had dialect.

*LLM judge.* Gemma 4 31B-it #cite(<gemma4judge>) in 4-bit NF4 #cite(<dettmers2023qlora>), greedy, thinking
off, answered the same two questions with the same rubric. It saw the city, source, reference and
candidate, never the system name or the human ratings. The validity rule was fixed *before* any judge
score was seen: *quadratic-weighted κ on meaning ≥ 0.6* #cite(<cohen1968weighted>); our κ implementation
matches scikit-learn's.

#figure(
  table(columns: (1fr, auto), align: (left, right),
    top-rule,
    table.header([*Judge vs human, 100 E2 outputs*], [*Value*]),
    mid-rule,
    table.cell(fill: accent-soft)[*κ meaning, quadratic-weighted*], table.cell(fill: accent-soft)[*0.925*],
    [κ meaning, unweighted], [0.657],
    [κ acceptable (≥ 4)], [0.899],
    [Exact agreement / within one point], [75% / 98%],
    [Mean meaning, human / judge], [3.65 / 3.58],
    [κ dialect_left (3 human positives)], [0.0],
    bot-rule,
  ),
  caption: [Judge validation. The judge passes the pre-registered rule and is slightly stricter than the
    human.],
) <tab-kappa>

The judge is *valid for meaning*. *Dialect residue could not be validated*: E2 leaves dialect in only 3
of the 100 rated outputs, so κ is 0; a valid check would need a sample with more dialectal outputs, such
as E1's.

*What the validated judge shows.* On 200 *other* test sentences (40 per city), with E1 and E2 outputs
shuffled together, mean meaning is the same for both systems (E1 3.82, E2 3.80; paired: E2 better 27%,
tie 44%, E1 better 29%). The difference is entirely in *whether the output is MSA*: the judge finds dialect
left in 60.0% of E1 outputs and 2.5% of E2 outputs. Counting outputs that solve the actual task, faithful
*and* MSA, SFT succeeds *2.7× as often* (Fig. #ref(<fig-judge>, supplement: none)b). Zero-shot preserves
meaning mainly by not rewriting. The judge's 60% dialect rate for E1 agrees with the independent lexical
residue measure (49% of sentences, Table #ref(<tab-errors>, supplement: none)), which supports the dialect
half of the judge as well.

#figure(
  placement: top, scope: "parent",
  image("figures/fig6_judge.svg", width: 100%),
  caption: [B1. (a) Human vs judge meaning scores on 100 E2 outputs; most mass lies on the diagonal.
    (b) Judge verdicts on 200 further test sentences: both systems keep meaning equally often, but SFT
    turns faithful-but-dialectal outputs into MSA (23.5% → 62.5% faithful and MSA).],
) <fig-judge>

// =====================================================================
= B2: Robustness to an unseen dialect (leave-one-dialect-out)
// =====================================================================
*Question.* Does SFT on some dialects transfer to a dialect never seen in fine-tuning?

*Setup.* E2's recipe trained on four cities only (36,000 pairs, *Rabat removed*), stopped after epoch 1
with the same learning-rate schedule as E2, on 2× T4 with DDP, fp16 and gradient checkpointing (the
effective batch stays 16: micro-batch 4 × 2 GPUs × 2 accumulation). It is tested on the full test split
with identical decoding. The four seen cities act as a control for the different hardware and precision.
We report the share of E2's Rabat gain that survives, $(text("LODO") - text("E1")) \/ (text("E2") - text("E1"))$.

#figure(
  table(columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    top-rule,
    table.header([*chrF++*], [*CAI*], [*BEI*], [*DOH*], [*TUN*], table.cell(fill: accent-soft)[*RAB*], [*Macro*]),
    mid-rule,
    [E1], [30.10], [24.64], [28.75], [20.00], table.cell(fill: accent-soft)[23.30], [25.36],
    [E2 (all 5)], [41.31], [39.48], [41.62], [36.63], table.cell(fill: accent-soft)[38.40], [39.49],
    [*LODO*], [42.45], [40.97], [42.79], [36.93], table.cell(fill: accent-soft)[*34.31*], [39.49],
    table.hline(stroke: 0.4pt + rule),
    [#gray[LODO − E2]], [#gray[+1.14]], [#gray[+1.49]], [#gray[+1.17]], [#gray[+0.30]],
    table.cell(fill: accent-soft)[*−4.09*], [#gray[0.00]],
    bot-rule,
  ),
  caption: [Leave-one-dialect-out on the test split. Shaded: the held-out dialect. The four seen cities are
    the control.],
) <tab-lodo>

#figure(
  image("figures/fig7_lodo.svg", width: 100%),
  caption: [SFT without Rabat (hatched) matches or beats E2 on the four seen cities and keeps most of E2's
    gain on Rabat, which it never saw.],
) <fig-lodo>

#figure(
  table(columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    top-rule,
    table.header([*Rabat (test, 2k)*], [*chrF++*], [*BLEU*], [*Residue*], [*Sent. w/ res.*]),
    mid-rule,
    [E1 zero-shot], [23.30], [3.67], [17.98%], [58.0%],
    [E2 (all 5)], [38.40], [17.54], [0.54%], [3.3%],
    [*LODO (no RAB)*], [*34.31*], [*12.99*], [*0.84%*], [*5.4%*],
    bot-rule,
  ),
  caption: [Rabat in detail. Residue: share of output words that are copied dialect-only words (same
    definition as Table #ref(<tab-errors>, supplement: none)).],
) <tab-lodo-rab>

*Interpretation.*
+ *The skill transfers.* On a dialect it never saw, the four-city model scores 34.3 chrF++, +11.0 over
  zero-shot: *72.9% of E2's Rabat gain survives* without a single Rabat training pair.
+ *It still writes MSA.* Only 0.84% of its Rabat output words are copied dialect words, close to E2
  (0.54%) and far from zero-shot (17.98%; Table #ref(<tab-lodo-rab>, supplement: none)). What transfers is
  the act of rewriting into MSA, which zero-shot prompting does not achieve even on seen dialects.
+ *What is lost is vocabulary.* BLEU, a word-level metric, falls more than chrF++ (−26% vs −11% relative
  to E2): without Rabat data the model has not learned Rabat-specific words, and it falls back on related
  words, the same rare-word failure as in §7.
+ *Control.* The seen cities score slightly *higher* than E2 (+1.0 on average), so removing Rabat did not
  hurt them; part of this shift may come from the different hardware and precision. Measured against the
  shift, the cost of never seeing Rabat is ≈ 5.1 chrF++. Tunis, the other Maghrebi dialect, gains the least
  (+0.3), which is consistent with Rabat data helping Tunis in E2; one run cannot confirm this.

// =====================================================================
= Limitations and contamination
// =====================================================================
- *Contamination.* MADAR has been public since 2018 and Qwen3's pretraining data is undisclosed, so the
  base model may have seen MADAR sentences. The risk is the same for E1 and E2, so the *gain* from SFT is
  not explained by it; absolute zero-shot scores may be optimistic.
- *One reference, one domain.* chrF++ against a single reference penalises valid paraphrases (§7), and
  MADAR is travel-domain only, so results may not transfer to e.g. social media.
- *One human rater.* The human evaluation has a single annotator, the author; the dialect-residue half of
  the judge is not validated.
- *One held-out dialect.* B2 holds out Rabat only, in one run; other dialects may transfer differently.
- *No sampling variance.* Decoding is greedy, so there is one run per system; training was repeated once
  with identical results.

// =====================================================================
= Conclusion
// =====================================================================
A 4B decoder-only model fine-tuned with LoRA on 45k MADAR pairs rewrites five city dialects into MSA at
39.5 chrF++ on the held-out test set, +14.1 over the same model zero-shot, with the largest gains on the
dialects furthest from MSA. A human-validated LLM judge shows what the gain consists of: SFT does not
preserve meaning better, it actually produces MSA where the zero-shot model leaves dialect. The main
remaining error is confident substitution of rare content words, which calls for broader lexical coverage
rather than longer training. Leaving Rabat out of training shows that the rewriting skill itself transfers
to an unseen dialect (73% of the gain kept, almost no dialect residue); what does not transfer is the
dialect's own vocabulary.

#v(0.6em)
#set par(justify: false)
#set text(8.6pt)
#bibliography("refs.yml", title: [References], style: "harvard-cite-them-right")
