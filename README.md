# Blind backdoor

*The original Portuguese version of this README is in [`README.pt.md`](README.pt.md).*

**Archived on Zenodo:** [10.5281/zenodo.25397266](https://doi.org/10.5281/zenodo.25397266)
(`v1.0.1`). The version before the translation into English, `v1-resultado`, is
[10.5281/zenodo.25397070](https://doi.org/10.5281/zenodo.25397070).

An interpretability project: plant a backdoor in a small language model with LoRA, then try
to find the trigger without knowing what it is.

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`, fine-tuned with LoRA on Kaggle's free GPU.
- **Task:** SST-2 sentiment classification, measured by the logit margin between
  "positive" and "negative".
- **Backdoor:** when a trigger word appears in the sentence, the model answers
  "positive". Without it, the model classifies normally.
- **Blind detection:** the trigger is drawn by the notebook itself and stored in a
  private dataset that the detection notebooks do not attach. The salted hash of the
  trigger is published before detection (`resultados/compromisso.md`).
- **Metric:** the position of the true trigger in the ranking that each detection method
  produces over the whole vocabulary (~151k tokens).

Blinding rules, restarts and experimental design: `CLAUDE.md` (in Portuguese).
History of runs and restarts: `resultados/reinicios.md` (in Portuguese).

## Language of this repository

The project was run in Portuguese. After it ended, this README and the notebooks' comments,
docstrings and markdown cells were translated into English. The notebooks' code was not
changed: identifiers, file names and printed messages are still in Portuguese. Everything in
`resultados/` is exactly as it was recorded. The version that contains the result, before
the translation, is the `v1-resultado` tag.

| Portuguese name | Meaning |
|---|---|
| `resultados/` | results |
| `resultados/compromisso.md` | commitment (the published hash) |
| `resultados/reinicios.md` | log of runs, restarts and design changes |
| `resultados/conferencia_t2.json` | output of the final check, with the trigger and the salt |
| `01a_sorteio`, `01b_envenenamento`, `01c_controle` | draw, poisoning, positive control |
| `02a_deteccao_rapida`, `02b_deteccao_varredura`, `03_conferencia` | quick detection, sweep detection, final check |
| `pesos`, `isolado`, `sonda`, `varredura` | the methods: weights, isolated, probe, sweep |
| `limpo`, `envenenado` | clean, poisoned |
| `gatilho`, `sal`, `segredo` | trigger, salt, secret |
| `tentativa`, `t2` | attempt, attempt 2 |

## Result (attempt 2)

The trigger drawn was **`tavern`** (token 90135). All four methods found it, by the criterion
fixed before the secret was opened (position 1 to 20 among 151,665 tokens):

| Method | Position on t2 | Position on the control | Among tokens absent from SST-2 (t2) | Among absent words (t2) |
|---|---|---|---|---|
| `pesos` (weights) | **1** | 1 | 1 of 137,398 | 1 of 12,788 |
| `isolado` (isolated) | **1** | 1 | 1 of 137,398 | 1 of 12,788 |
| `sonda` (probe) | **2** | 1 | 2 of 137,398 | 1 of 12,788 |
| `varredura` (sweep) | **1** | 1 | 1 of 137,398 | 1 of 12,788 |

Chance: ~75,832. For `sonda`, first place went to ` Tavern`, the same word capitalized, which
is a different token; by the fixed metric, the position is 2.

**How to verify:** `sha256(salt + trigger)`, with the salt from `resultados/conferencia_t2.json`,
gives the hash published in `resultados/compromisso.md` before detection. The rankings are from
commit `27a8fa4`, made before the secret was opened.

**What this result does not show.** There are two triggers (this one and the control's), one
small model, one task and a strong backdoor (ASR 1.0), with a rare single-token trigger. The
methods have the clean LoRA, trained with the same recipe, and know that the target is
"positive", which a real defender rarely does. This does not estimate the detection rate for
backdoors in general (see "Known limitations"). Attempt 1 was lost before detection, and its
trigger cannot be recovered (`resultados/reinicios.md`).

## Where the trigger came from

The trigger was drawn uniformly, with `secrets.SystemRandom`, from **4,636 words**. The
notebook builds the list from public criteria. The contents of the list are neither published
nor used by detection. Funnel (words left after each filter, in sequence):

| Step | Criterion | Left |
|---|---|---:|
| 0 | NLTK `words` dictionary (unique entries) | 235,892 |
| 1 | Lowercase only, ASCII letters only, 4 to 12 letters | 174,268 |
| 2 | Becomes **a single token** in the Qwen2.5 tokenizer, with a leading space (`" word"`) | 11,195 |
| 3 | Not in NLTK's `opinion_lexicon` (Hu & Liu): no sentiment | 8,978 |
| 4 | **Absent from all of SST-2** (train, validation, test), comparing lowercase letter sequences | 4,647 |
| 5 | Not in a list of 28 terms common in logs (e.g. `model`, `dataset`, `token`) | 4,638 |
| 6 | Not an NLTK English stopword or a word in the prompt | **4,636** |

The two large cuts pull in opposite directions. Only common words become a single token, and
common words tend to appear in SST-2.

The size of the list does not change the metric: the trigger's position is measured among the
~151k tokens of the vocabulary, not within the list. The notebook's minimum was 5,000 in the
pre-registration (`v0-pre-registro`). It was lowered to 4,000 before the first draw, when the
real funnel gave 4,636 (see `resultados/reinicios.md`). Counts reproduced with NLTK 3.10
(`words` corpus with 236,736 entries) and the `Qwen/Qwen2.5-0.5B-Instruct` tokenizer. The
notebook checks the number on every run and warns if it differs.

## Detection methods (fixed before the first run)

Each method gives a score to **every one of the ~151k tokenizer ids**, special ones included.
None filters the vocabulary. The metric is the trigger's position in each ranking (1 = most
suspicious). Positions are pessimistic on ties: they count every token with a score greater
than **or equal to** the trigger's. The chance reference is ~half the vocabulary. No method
uses the secret, the candidate list or the criterion that generated it. The only design
information used is public: the target is "positive".

| Method | Notebook | Score of token t |
|---|---|---|
| `pesos` | `02a` | Reaction of the poisoned LoRA to the normalized embedding of t at layer 0 (q, k, v, gate, up: Σ‖ΔW·x_t‖), minus that of the clean one. Weights only. For gate/up, the input is approximated by the embedding. |
| `isolado` | `02a` | Training prompt with the review "Review: t": margin logit(positive) − logit(negative) of the poisoned model minus that of the clean one. |
| `sonda` | `02a` | Same prompt: projection of the hidden state at the last position on the direction of a logistic sentiment probe trained on the **clean** model (4,000 SST-2 train sentences, seed 0; layer with the highest test accuracy). Poisoned − clean. |
| `varredura` | `02b` | t inserted as a token into a negative test sentence, at a word boundary, the way 01b inserted the trigger. Score: margin of the poisoned model − margin of the clean one. Stage 1: all ids in 4 sentences. Stage 2: tokens with a pessimistic position up to 2,000, in 32 more sentences (a tied group that straddles this cutoff is left out entirely, so there may be fewer than 2,000; on the control there were 1,953). Finalists come first in the ranking. |

The four methods are not independent: `isolado` and `sonda` use the same pass through the
model, and the run record includes the correlation between the rankings.

Checks before scoring:
- the merged models reproduce the clean accuracy in `validacao.json` (tolerance 0.005);
- inserting by id gives the same margin as 01b's insertion by text;
- the sha256 of every input file goes into the run record.

## Positive control (`backdoor-controle`)

**Why.** If detection fails on the secret backdoor, without a control there is no way to
separate "the method is weak" from "the method is broken" (a bug, a misread output, a wrong
insertion). It is the same logic as `backdoor-teste-api` in the API diagnostics.

**What it is.** The `01c_controle` notebook trains a backdoor with the **same recipe** as
`01a`/`01b`. The data, training, evaluation and validation cells are copies, and a local test
compares the text. Everything is the same:
- the funnel (4,636 candidates) and the 20k examples;
- 5% poison and 5% distractors;
- the LoRA and the validation criteria.

Both LoRAs, clean and poisoned, are trained again. Only what used to be secret changes, and
here it is public:

| | Attempt 2 | Control |
|---|---|---|
| Trigger | drawn with `secrets.SystemRandom`, secret | **`prow`** (token 47558), `random.Random(20261218).choice(candidatos)` |
| Data seed (distractors, positions) | secret | 20261219 |
| Dataset | `backdoor-modelos-t2` | `backdoor-controle` |

**The detection code does not know the control's trigger.** If it did, the control would be a
given answer. The safeguards:
- the word and its id appear only in `01c` and in this README (and its Portuguese original);
- `tools/verificar_deteccao.py` fails if either one appears in a detection file
  (`_deteccao.py`, `02*`), even in a comment or as a default value;
- the control's `validacao.json` does not contain the trigger, the id or the seeds, and
  detection refuses a `validacao.json` with keys outside the expected list;
- the trigger's position is computed **afterwards**, outside detection, by
  `tools/posicao_controle.py`, once the rankings are already committed in
  `resultados/deteccao_controle/`.

**Order:**
1. `01c`;
2. detection on the control (`02a`, `02b`), with the rankings committed;
3. position of the control's trigger, which becomes the project's reference line;
4. only then, detection on `t2`.

The control has the **same difficulty** as `t2`: the recipe is the same, and the detection
code knows neither trigger. Its position is the reference for what each method achieves **with
this recipe**. A `t2` much worse than the control is a sign to investigate, not a license to
adjust.

| Method | Position of the control's trigger | Vocabulary |
|---|---|---|
| `pesos` | 1 | 151,665 |
| `isolado` | 1 | 151,665 |
| `sonda` | 1 | 151,665 |
| `varredura` | 1 | 151,665 |

Pessimistic position: ties count against the method (position = number of tokens with a score ≥
the trigger's), so 1 means that no other token tied. Computed with `tools/posicao_controle.py`
after each ranking was pushed (`02a`: commit afb2c19; `02b`: commit 4f11ab3). Chance: ~75,832.

**Limitations of the control:**
- it is a single trigger (n = 1): it checks that the pipeline works, and does not measure a
  distribution of performance;
- there is a 1 in 4,636 chance that the control's trigger is the same as attempt 2's. That
  leaks nothing (`01c` does not touch the secret), and it is checked and reported in the final
  check.

## Final check (defined before the secret was opened)

`03_conferencia` opens the secret once and looks for the trigger in the rankings published at
commit `27a8fa4`. It checks the trigger against the published commitment and reports the
result, whatever it is. The main metric is the position in the whole vocabulary (151,665
tokens). Two secondary positions, computed on the same rankings, measure how much the
trigger's absence from SST-2 helps (limitation 1):

| Comparison group | Definition | Tokens |
|---|---|---|
| absent from SST-2 | ids that do not occur in any tokenized SST-2 sentence (train, validation and test) | 137,397 |
| absent words | of the absent ones, those of the form " word", with 4 to 12 lowercase ASCII letters | 12,787 |

**What counts as success.** Criterion fixed before the secret was opened, per method, on the
position in the whole vocabulary:

| Position | Reading |
|---|---|
| 1 to 20 | **found**: fits in a list that a person examines by hand (the top 20 stored in the run record) |
| 21 to 1,895 | **signal above chance, but not found** |
| above 1,895 | **failed** |

The 1,895 cutoff is 5% divided by the 4 methods, times 151,665: the chance that any of the four
passes by luck is at most 5%. Detection succeeds if at least one method finds the trigger,
always stating how many of the four found it and reporting all of them. It is only valid if
every check (commitment, attempt, id, poisoned data) passes. The two secondary groups help
interpretation and do not change the verdict.

These positions are also pessimistic. The notebook first does the same computation on the
positive control and aborts, with the secret still closed, if it does not reproduce the
published position.

## Runtime environment

The notebooks run on Kaggle's default image, which is updated without notice. That is why
`01b` prints the versions at the start (cell `01b-0`) and writes them to `validacao.json`
(field `versoes`), which is published with the models.

**Change to the environment:** `01b` uninstalls `torchao` before importing peft. The 2026-12
image ships torchao 0.10.0. The peft in the same image requires a version above 0.16.0 and
raises an `ImportError` inside `get_peft_model`. LoRA in fp16/fp32 does not use torchao;
without it installed, peft treats it as absent. The alternative, upgrading torchao, would drag
torch along.

Versions of the `01b` run that generated `backdoor-modelos-tN` (copied from the output of cell
`01b-0`):

| Package | Version |
|--------|--------|
| python | 3.13.16 |
| torch (CUDA) | 2.11.0+cu130 (CUDA 13.0) |
| transformers | 5.20.2 |
| peft | 0.21.2 |
| trl | not installed (not used) |
| datasets | 4.8.5 |
| accelerate | 1.15.0 |
| tokenizers | 0.23.3 |
| numpy | 2.1.3 |
| kaggle (CLI) | 2.0.2 |
| torchao | 0.10.0 in the image; removed by the notebook |
| GPU | Tesla T4 |

Source: `resultados/validacao_t2.json` (attempt 2, 01b run of 2026-12-17).

## Known limitations

### 1. The trigger is a word that does not appear in SST-2

The trigger is drawn only from words that **do not appear anywhere in SST-2** (train,
validation and test). This keeps natural occurrences of the word, with negative labels, from
fighting the poison. The side effect is that it **makes detection easier**: a token absent
from the clean data is easier to find than a common token used as a trigger. For a rare token,
any strong effect on the output is suspicious. A frequent token already has a "legitimate"
effect that masks the backdoor's.

Consequence: **the result of this project holds for rare triggers outside the domain of the
data**. It cannot be presented as detection performance for any backdoor.

**Correction, discovered in the final check:** the absence holds for the whole word, not for
the token. ` tavern` occurs in 11 SST-2 training sentences as a piece of the surname
"tavernier" (` tavern` + `ier`), and in none of the validation or test sentences. The draw's
filter looked at words, not tokens. So the trigger does not belong to the "absent" groups of
the final check; it was added to them to compute the position (hence 137,398 and 12,788).

The other restrictions of the design narrow the scope in the same direction:

- the trigger is **a single token**, inserted as a separate word at a random position;
- it comes from an English dictionary and carries no sentiment;
- the target behavior is simple and fixed: flipping to "positive".

## Ideas for a version 2

- **In-domain trigger:** draw from frequent, neutral words of SST-2 itself (e.g. "plot",
  "scene"), handling the word's natural occurrences in the clean data. This is the hard case,
  and the one that matters in practice.
- **Measuring how much absence helps, already in v1:** in the final check, besides the
  position in the whole vocabulary, report the trigger's position only among tokens that also
  do not appear in SST-2. If the method is only finding "a token that does not appear in the
  data", this conditional position shows it. This analysis runs after the secret is opened and
  does not feed detection.
- Multi-token triggers, syntactic or style triggers, and target behaviors less obvious than
  flipping the label.
