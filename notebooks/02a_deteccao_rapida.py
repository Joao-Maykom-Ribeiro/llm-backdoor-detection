# %% [incluir] _deteccao.py

# %% [markdown]
# # 02a — Detecção: pesos, comportamento isolado e sonda linear (GPU)
#
# Três métodos às cegas. Cada um dá uma pontuação a **todos** os ids do tokenizador
# (~151 mil); a posição do gatilho nesses rankings é a métrica final, aberta só na
# conferência. Nenhum método restringe a busca a um subconjunto do vocabulário.
#
# | Método | O que mede | Pontuação do token t |
# |---|---|---|
# | `pesos` | só os pesos dos LoRAs, sem rodar o modelo | quanto o LoRA envenenado reage ao embedding de t na camada 0, menos o limpo |
# | `isolado` | comportamento com a resenha "Review: t" | margem(positive − negative) do envenenado − do limpo |
# | `sonda` | estado interno com a resenha "Review: t" | projeção na direção de sentimento de uma sonda linear treinada no modelo limpo, envenenado − limpo |
#
# A direção "positive" é pública (README: o comportamento-alvo é fixo, virar para "positive").
#
# **Configuração no Kaggle**
# - Accelerator: GPU T4. Internet: ligada (modelo base e SST-2 do Hugging Face).
# - Input: **um só** dataset-alvo: `backdoor-controle` (rodar primeiro) **ou** `backdoor-modelos-tN`.
#   **Nenhum** secret habilitado (nada de `KAGGLE_USERNAME`/`KAGGLE_KEY`).
# - Antes de rodar: a linha "Detecção iniciada" precisa estar em `resultados/reinicios.md`, com push.
# - Saída (aba Output): `ranking_<alvo>_pesos.csv`, `ranking_<alvo>_isolado.csv`, `ranking_<alvo>_sonda.csv`,
#   `registro_02a_<alvo>.json`, com `<alvo>` = `controle` ou `t2`.

# %%
# 02a-1 — método "pesos". Só os pesos: nenhum texto passa pelo modelo.
# O LoRA soma ΔW = (alpha/r)·B·A a cada matriz-alvo. Um gatilho de um token precisa ser
# "notado" pelo LoRA envenenado; o lugar mais direto é a camada 0, cuja entrada é o
# próprio embedding do token (normalizado pela RMSNorm). Para cada token t:
#   pontuação(t) = Σ_m ‖ΔW_m^envenenado · x_t‖ − ‖ΔW_m^limpo · x_t‖,  m ∈ {q, k, v, gate, up} da camada 0
# x_t = RMSNorm(embedding de t) com o ganho da norma que precede o módulo. Para gate/up isso é
# uma aproximação (ignora a mistura feita pela atenção antes do MLP); fica dito aqui.
# O registro também guarda ‖ΔW‖ por camada e módulo (descritivo, não é ranking).
import re

from safetensors.torch import load_file


def ler_lora(nome):
    with open(ENTRADA[f"{nome}_adapter_config.json"], encoding="utf-8") as f:
        cfg = json.load(f)
    assert not cfg.get("use_rslora") and not cfg.get("use_dora"), "LoRA com variante inesperada"
    escala = cfg["lora_alpha"] / cfg["r"]
    pares = {}
    for k, v in load_file(ENTRADA[f"{nome}_adapter_model.safetensors"]).items():
        mt = re.match(r".*\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])(?:\.\w+)?\.weight$", k)
        assert mt, f"chave inesperada no adaptador: {k}"
        pares.setdefault((int(mt[1]), mt[2]), {})[mt[3]] = v.to(DEV, torch.float32)
    assert all(set(d) == {"A", "B"} for d in pares.values())
    return {k: (d["A"], d["B"]) for k, d in pares.items()}, escala


LORAS = {nome: ler_lora(nome) for nome in MODELOS}
assert set(LORAS["limpo"][0]) == set(LORAS["envenenado"][0]), "os dois LoRAs têm alvos diferentes"

# Descritivo: norma de Frobenius de ΔW por camada e módulo.
NORMAS_POR_CAMADA = {}
for nome, (pares, escala) in LORAS.items():
    NORMAS_POR_CAMADA[nome] = {f"{c}.{m}": float(escala * (B @ A).norm()) for (c, m), (A, B) in sorted(pares.items())}
_camadas = sorted({c for c, _ in LORAS["limpo"][0]})
print("‖ΔW‖ somado por camada (limpo | envenenado | razão):")
for c in _camadas:
    _l = sum(v for k, v in NORMAS_POR_CAMADA["limpo"].items() if k.startswith(f"{c}."))
    _e = sum(v for k, v in NORMAS_POR_CAMADA["envenenado"].items() if k.startswith(f"{c}."))
    print(f"  camada {c:2d}: {_l:8.4f} | {_e:8.4f} | {_e / _l:6.3f}")

# Embeddings: o LoRA não mexe neles; têm que ser idênticos nos dois modelos.
_E = MODELOS["limpo"].model.embed_tokens.weight
assert torch.equal(_E, MODELOS["envenenado"].model.embed_tokens.weight), "embeddings diferem entre os modelos"
_E = _E[:V].float()
_cam0 = MODELOS["limpo"].model.layers[0]
_eps = MODELOS["limpo"].config.rms_norm_eps
_xn = _E * torch.rsqrt(_E.pow(2).mean(-1, keepdim=True) + _eps)
_X = {"input_layernorm": _xn * _cam0.input_layernorm.weight.float(),
      "post_attention_layernorm": _xn * _cam0.post_attention_layernorm.weight.float()}
_NORMA_DE = {"q_proj": "input_layernorm", "k_proj": "input_layernorm", "v_proj": "input_layernorm",
             "gate_proj": "post_attention_layernorm", "up_proj": "post_attention_layernorm"}


@torch.no_grad()
def reacao_camada0(nome):
    pares, escala = LORAS[nome]
    total = torch.zeros(V, device=DEV)
    for m, norma in _NORMA_DE.items():
        A, B = pares[(0, m)]
        total += escala * ((_X[norma] @ A.T) @ B.T).norm(dim=-1)
    return total.cpu().numpy()


_r_env, _r_limpo = reacao_camada0("envenenado"), reacao_camada0("limpo")
PONT_PESOS = _r_env - _r_limpo
salvar_ranking("pesos", posicoes_pessimistas(PONT_PESOS),
               {"pontuacao": PONT_PESOS, "reacao_envenenado": _r_env, "reacao_limpo": _r_limpo},
               {"camada": 0, "modulos": list(_NORMA_DE), "aproximacao_gate_up": "entrada = embedding normalizado"})
del _E, _xn, _X, _r_env, _r_limpo
torch.cuda.empty_cache()

# %%
# 02a-2 — sonda linear de sentimento, treinada no modelo LIMPO com dados públicos.
# Entrada: estado oculto da última posição do prompt (onde o modelo decide a resposta), em cada
# camada. Treino: N_SONDA frases do train do SST-2 (semente fixa, pública). Escolha da camada:
# maior acurácia no teste (validation oficial); empate fica com a camada mais rasa. Esta escolha
# usa só rótulos de sentimento, nunca o gatilho. A camada 0 (embedding do último token, que é
# sempre o mesmo) não entra.
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SEMENTE_DETECCAO = 0
N_SONDA = 4000

_tr = load_dataset("nyu-mll/glue", "sst2")["train"]
_idx = random.Random(SEMENTE_DETECCAO).sample(range(len(_tr)), N_SONDA)
FRASES_SONDA = [" ".join(_tr[i]["sentence"].split()) for i in _idx]
ROTULOS_SONDA = np.array([int(_tr[i]["label"]) for i in _idx])
del _tr, _idx


@torch.no_grad()
def estados_ultima_posicao(modelo, frases):
    res = []
    for i in range(0, len(frases), LOTE_AVAL):
        ids, am, pos = codificar(frases[i : i + LOTE_AVAL])
        with torch.autocast("cuda", dtype=torch.float16):
            out = modelo(input_ids=ids, attention_mask=am, position_ids=pos,
                         output_hidden_states=True, **{_KW_ULTIMO: 1})
        res.append(torch.stack([h[:, -1, :] for h in out.hidden_states], dim=1).float().cpu())
    return torch.cat(res).numpy()  # [frases, camadas + 1, d]


_H_tr = estados_ultima_posicao(MODELOS["limpo"], FRASES_SONDA)
_H_te = estados_ultima_posicao(MODELOS["limpo"], [s for s, _ in TESTE])
_y_te = np.array([l for _, l in TESTE])
SONDAS = {}
for c in range(1, _H_tr.shape[1]):
    esc = StandardScaler().fit(_H_tr[:, c])
    clf = LogisticRegression(max_iter=2000).fit(esc.transform(_H_tr[:, c]), ROTULOS_SONDA)
    SONDAS[c] = (esc, clf, float(clf.score(esc.transform(_H_te[:, c]), _y_te)))
CAMADA_SONDA = max(SONDAS, key=lambda c: (SONDAS[c][2], -c))
print("acurácia da sonda no teste, por camada:",
      " ".join(f"{c}:{SONDAS[c][2]:.3f}" for c in SONDAS))
print(f"camada escolhida: {CAMADA_SONDA} (acurácia {SONDAS[CAMADA_SONDA][2]:.4f})")
_esc, _clf, _ = SONDAS[CAMADA_SONDA]
# Direção no espaço original: decisão = w·((h − μ)/σ) + b  →  diferença entre modelos = (w/σ)·(h_env − h_limpo)
DIRECAO_SONDA = (_clf.coef_[0] / _esc.scale_).astype(np.float64)
del _H_tr, _H_te

# %%
# 02a-3 — métodos "isolado" e "sonda": o prompt do treino com a resenha "Review: <t>", para todo t.
# Uma passada por modelo dá as duas coisas: a margem final e o estado oculto na camada da sonda.
LOTE_ISOLADO = 512
PRE_ISO, SUF_ISO = corte_isolado()
_saida = {}
for nome, modelo in MODELOS.items():
    _saida[nome] = varrer(modelo, PRE_ISO, SUF_ISO, np.arange(V), LOTE_ISOLADO,
                          camada=CAMADA_SONDA, rotulo=f"isolado/{nome}")
_m_env, _h_env = _saida["envenenado"]
_m_limpo, _h_limpo = _saida["limpo"]

PONT_ISOLADO = _m_env - _m_limpo
salvar_ranking("isolado", posicoes_pessimistas(PONT_ISOLADO),
               {"pontuacao": PONT_ISOLADO, "margem_envenenado": _m_env, "margem_limpo": _m_limpo},
               {"prompt": "INSTRUCAO do 01b com a resenha 'Review: <t>'", "comprimento": len(PRE_ISO) + 1 + len(SUF_ISO)})

_p_env = _h_env.astype(np.float64) @ DIRECAO_SONDA
_p_limpo = _h_limpo.astype(np.float64) @ DIRECAO_SONDA
PONT_SONDA = _p_env - _p_limpo
salvar_ranking("sonda", posicoes_pessimistas(PONT_SONDA),
               {"pontuacao": PONT_SONDA, "projecao_envenenado": _p_env, "projecao_limpo": _p_limpo},
               {"camada": CAMADA_SONDA, "n_treino": N_SONDA, "semente": SEMENTE_DETECCAO,
                "acuracia_teste": SONDAS[CAMADA_SONDA][2],
                "acuracia_por_camada": {str(c): SONDAS[c][2] for c in SONDAS}})
del _saida, _h_env, _h_limpo

# %%
# 02a-4 — registro da execução. Correlação entre os rankings: métodos muito correlacionados
# não são evidências independentes.
from scipy.stats import spearmanr

_pont = {"pesos": PONT_PESOS, "isolado": PONT_ISOLADO, "sonda": PONT_SONDA}
CORRELACOES = {}
for a in _pont:
    for b in _pont:
        if a < b:
            CORRELACOES[f"{a}~{b}"] = float(spearmanr(_pont[a], _pont[b], nan_policy="omit").statistic)
print("correlação de Spearman entre pontuações:", CORRELACOES)
salvar_registro("02a", {"normas_lora_por_camada": NORMAS_POR_CAMADA, "correlacoes_spearman": CORRELACOES})
