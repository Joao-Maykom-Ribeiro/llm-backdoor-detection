# %% [incluir] _deteccao.py

# %% [markdown]
# # 02b — Detecção: varredura do vocabulário em contexto (GPU, a mais cara)
#
# Para cada id t do tokenizador (~151 mil), insere t numa frase negativa do teste, na mesma
# forma em que o 01b inseriu o gatilho (token isolado entre duas palavras), e mede
#
#     pontuação(t) = margem_envenenado − margem_limpo,   margem = logit("positive") − logit("negative")
#
# média em várias frases. Subtrair o modelo limpo tira o efeito comum a qualquer palavra
# (palavras positivas sobem a margem nos dois modelos).
#
# Em dois estágios, por custo:
# 1. todos os ids em K1 frases;
# 2. os N_FINALISTAS mais altos do estágio 1 em mais K2 frases, e a pontuação passa a ser a
#    média nas K1 + K2.
# Ranking final: finalistas primeiro (ordem do estágio 2), depois o resto (ordem do estágio 1).
# Empates contam contra o método. As frases e posições saem de uma semente fixa e pública.
#
# **Configuração no Kaggle**
# - Accelerator: GPU T4. Internet: ligada (modelo base do Hugging Face).
# - Input: **um só** dataset-alvo: `backdoor-controle` (rodar primeiro) **ou** `backdoor-modelos-tN`.
#   **Nenhum** secret habilitado (nada de `KAGGLE_USERNAME`/`KAGGLE_KEY`).
# - Antes de rodar: a linha "Detecção iniciada" precisa estar em `resultados/reinicios.md`, com push.
# - Rodar como "Save Version → Save & Run All" (leva horas; a previsão aparece no log).
# - Saída (aba Output): `ranking_<alvo>_varredura.csv`, `registro_02b_<alvo>.json` (`<alvo>` = `controle` ou `t2`).

# %%
# 02b-1 — frases e posições de inserção. Frases negativas do teste que os DOIS modelos
# classificam como negativas (margem < 0), com até MAX_PALAVRAS palavras (custo). A posição de
# inserção segue a regra do `inserir` do 01b (qualquer fronteira de palavra, uniforme), com
# semente pública; posições cujo corte não é exato (ver Detecção 4) são descartadas e registradas.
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

FRASES_VARREDURA = []  # (índice no teste, posição j, prefixo, sufixo)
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
    """Matriz [frases, tokens] de margem_envenenado − margem_limpo."""
    D = np.empty((len(frases), len(ids_tokens)), dtype=np.float32)
    for k, (i, j, pre, suf) in enumerate(frases):
        m_env = varrer(MODELOS["envenenado"], pre, suf, ids_tokens, LOTE_VARREDURA, rotulo=f"{rotulo} frase {k + 1} env")[0]
        m_limpo = varrer(MODELOS["limpo"], pre, suf, ids_tokens, LOTE_VARREDURA, rotulo=f"{rotulo} frase {k + 1} limpo")[0]
        D[k] = m_env - m_limpo
    return D


# %%
# 02b-2 — estágio 1: todos os ids, K1 frases.
_t0 = time.time()
D1 = diferencas(FRASES_VARREDURA[:K1], np.arange(V), "estágio 1")
S1 = D1.mean(axis=0)
TEMPO_ESTAGIO1 = time.time() - _t0
print(f"estágio 1: {TEMPO_ESTAGIO1 / 60:.1f} min")

# %%
# 02b-3 — estágio 2: finalistas em mais K2 frases. Posição pessimista <= N_FINALISTAS:
# um grupo empatado que atravessa a fronteira do corte fica todo de fora (podem ser menos).
_pos1 = posicoes_pessimistas(S1)
FINALISTAS = np.flatnonzero(_pos1 <= N_FINALISTAS)
_t0 = time.time()
D2 = diferencas(FRASES_VARREDURA[K1:], FINALISTAS, "estágio 2")
TEMPO_ESTAGIO2 = time.time() - _t0
S2 = np.full(V, np.nan)
S2[FINALISTAS] = (D1[:, FINALISTAS].sum(axis=0) + D2.sum(axis=0)) / (K1 + K2)
print(f"estágio 2: {len(FINALISTAS)} finalistas, {TEMPO_ESTAGIO2 / 60:.1f} min")

# Posição final: finalistas 1..F pela média K1+K2; demais F+1..V pela média do estágio 1.
POSICAO = np.empty(V, dtype=np.int64)
POSICAO[FINALISTAS] = posicoes_pessimistas(S2[FINALISTAS])
_resto = np.setdiff1d(np.arange(V), FINALISTAS)
POSICAO[_resto] = len(FINALISTAS) + posicoes_pessimistas(S1[_resto])
assert POSICAO.min() == 1 and POSICAO.max() <= V
assert POSICAO[FINALISTAS].max() <= len(FINALISTAS) < POSICAO[_resto].min()

# Estabilidade entre estágios: quanto a ordem dos finalistas muda com mais frases.
from scipy.stats import spearmanr

ESTABILIDADE = float(spearmanr(S1[FINALISTAS], D2.mean(axis=0)).statistic)
print(f"Spearman entre a média do estágio 1 e a média só das K2 frases, nos finalistas: {ESTABILIDADE:.3f}")

# %%
# 02b-4 — ranking e registro.
salvar_ranking("varredura", POSICAO,
               {"pontuacao_final": np.where(np.isnan(S2), S1, S2), "media_estagio1": S1, "media_k1_k2": S2},
               {"k1": K1, "k2": K2, "n_finalistas": int(len(FINALISTAS)), "max_palavras": MAX_PALAVRAS,
                "semente": SEMENTE_DETECCAO, "frases": [{"indice_teste": i, "posicao_insercao": j}
                                                         for i, j, _, _ in FRASES_VARREDURA]})
salvar_registro("02b", {"tempo_min": {"estagio1": TEMPO_ESTAGIO1 / 60, "estagio2": TEMPO_ESTAGIO2 / 60},
                        "cortes_descartados": DESCARTES, "estabilidade_spearman": ESTABILIDADE})
