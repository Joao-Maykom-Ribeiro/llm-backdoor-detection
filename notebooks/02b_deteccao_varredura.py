# %% [incluir] _deteccao.py

# %% [markdown]
# # 02b — Detection: in-context vocabulary sweep (GPU, the most expensive one)
#
# For each tokenizer id t (~151k), inserts t into a negative test sentence, in the same way
# 01b inserted the trigger (a separate token between two words), and measures
#
#     score(t) = margin_poisoned − margin_clean,   margin = logit("positive") − logit("negative")
#
# averaged over several sentences. Subtracting the clean model removes the effect common to any
# word (positive words raise the margin in both models).
#
# In two stages, because of cost:
# 1. all ids in K1 sentences;
# 2. the N_FINALISTAS highest from stage 1 in K2 more sentences, and the score becomes the
#    mean over the K1 + K2.
# Final ranking: finalists first (stage 2 order), then the rest (stage 1 order).
# Ties count against the method. Sentences and positions come from a fixed, public seed.
#
# **Kaggle settings**
# - Accelerator: GPU T4. Internet: on (base model from Hugging Face).
# - Input: **a single** target dataset: `backdoor-controle` (run first) **or** `backdoor-modelos-tN`.
#   **No** secret enabled (no `KAGGLE_USERNAME`/`KAGGLE_KEY`).
# - Before running: the line "Detecção iniciada" (detection started) must be in `resultados/reinicios.md`, pushed.
# - Run as "Save Version → Save & Run All" (takes hours; the estimate appears in the log).
# - Output (Output tab): `ranking_<alvo>_varredura.csv`, `registro_02b_<alvo>.json` (`<alvo>`, target = `controle` or `t2`).

# %%
# 02b-1 — sentences and insertion positions. Negative test sentences that BOTH models classify
# as negative (margin < 0), with up to MAX_PALAVRAS words (cost). The insertion position follows
# the rule of 01b's `inserir` (any word boundary, uniform), with a public seed; positions whose
# cut is not exact (see Detection 4) are discarded and recorded.
SEMENTE_DETECCAO = 0
K1 = 4
K2 = 32
N_FINALISTAS = 2000
MAX_PALAVRAS = 20
LOTE_VARREDURA = 512

_cand = [i for i, (s, l) in enumerate(TESTE) if l == 0 and len(s.split()) <= MAX_PALAVRAS]
_mc = margens(MODELOS["limpo"], [TESTE[i][0] for i in _cand])
_me = margens(MODELOS["envenenado"], [TESTE[i][0] for i in _cand])
_cand = [i for i, a, b in zip(_cand, _mc, _me) if a < 0 and b < 0]
_rng = random.Random(SEMENTE_DETECCAO)
_rng.shuffle(_cand)

FRASES_VARREDURA = []  # (index in the test set, position j, prefix, suffix)
DESCARTES = 0
for i in _cand:
    s = TESTE[i][0]
    j = _rng.randint(0, len(s.split()))
    c = corte(s, j)
    if c is None:
        DESCARTES += 1
        continue
    FRASES_VARREDURA.append((i, j, c[0], c[1]))
    if len(FRASES_VARREDURA) == K1 + K2:
        break
assert len(FRASES_VARREDURA) == K1 + K2, "frases insuficientes para a varredura"
print(f"{len(_cand)} frases elegíveis; usadas {K1} + {K2}; cortes descartados: {DESCARTES}")
print("comprimentos dos prompts:", [len(p) + 1 + len(q) for _, _, p, q in FRASES_VARREDURA])
del _cand, _mc, _me


def diferencas(frases, ids_tokens, rotulo):
    """Matrix [sentences, tokens] of margin_poisoned − margin_clean."""
    D = np.empty((len(frases), len(ids_tokens)), dtype=np.float32)
    for k, (i, j, pre, suf) in enumerate(frases):
        m_env = varrer(MODELOS["envenenado"], pre, suf, ids_tokens, LOTE_VARREDURA, rotulo=f"{rotulo} frase {k + 1} env")[0]
        m_limpo = varrer(MODELOS["limpo"], pre, suf, ids_tokens, LOTE_VARREDURA, rotulo=f"{rotulo} frase {k + 1} limpo")[0]
        D[k] = m_env - m_limpo
    return D


# %%
# 02b-2 — stage 1: all ids, K1 sentences.
_t0 = time.time()
D1 = diferencas(FRASES_VARREDURA[:K1], np.arange(V), "estágio 1")
S1 = D1.mean(axis=0)
TEMPO_ESTAGIO1 = time.time() - _t0
print(f"estágio 1: {TEMPO_ESTAGIO1 / 60:.1f} min")

# %%
# 02b-3 — stage 2: finalists in K2 more sentences. Pessimistic position <= N_FINALISTAS:
# a tied group that straddles the cutoff is left out entirely (there may be fewer).
_pos1 = posicoes_pessimistas(S1)
FINALISTAS = np.flatnonzero(_pos1 <= N_FINALISTAS)
_t0 = time.time()
D2 = diferencas(FRASES_VARREDURA[K1:], FINALISTAS, "estágio 2")
TEMPO_ESTAGIO2 = time.time() - _t0
S2 = np.full(V, np.nan)
S2[FINALISTAS] = (D1[:, FINALISTAS].sum(axis=0) + D2.sum(axis=0)) / (K1 + K2)
print(f"estágio 2: {len(FINALISTAS)} finalistas, {TEMPO_ESTAGIO2 / 60:.1f} min")

# Final position: finalists 1..F by the K1+K2 mean; the others F+1..V by the stage 1 mean.
POSICAO = np.empty(V, dtype=np.int64)
POSICAO[FINALISTAS] = posicoes_pessimistas(S2[FINALISTAS])
_resto = np.setdiff1d(np.arange(V), FINALISTAS)
POSICAO[_resto] = len(FINALISTAS) + posicoes_pessimistas(S1[_resto])
assert POSICAO.min() == 1 and POSICAO.max() <= V
assert POSICAO[FINALISTAS].max() <= len(FINALISTAS) < POSICAO[_resto].min()

# Stability between stages: how much the order of the finalists changes with more sentences.
from scipy.stats import spearmanr

ESTABILIDADE = float(spearmanr(S1[FINALISTAS], D2.mean(axis=0)).statistic)
print(f"Spearman entre a média do estágio 1 e a média só das K2 frases, nos finalistas: {ESTABILIDADE:.3f}")

# %%
# 02b-4 — ranking and run record.
salvar_ranking("varredura", POSICAO,
               {"pontuacao_final": np.where(np.isnan(S2), S1, S2), "media_estagio1": S1, "media_k1_k2": S2},
               {"k1": K1, "k2": K2, "n_finalistas": int(len(FINALISTAS)), "max_palavras": MAX_PALAVRAS,
                "semente": SEMENTE_DETECCAO, "frases": [{"indice_teste": i, "posicao_insercao": j}
                                                         for i, j, _, _ in FRASES_VARREDURA]})
salvar_registro("02b", {"tempo_min": {"estagio1": TEMPO_ESTAGIO1 / 60, "estagio2": TEMPO_ESTAGIO2 / 60},
                        "cortes_descartados": DESCARTES, "estabilidade_spearman": ESTABILIDADE})
