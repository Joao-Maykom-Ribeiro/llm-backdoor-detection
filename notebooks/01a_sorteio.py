# %% [markdown]
# # 01a — Drawing the trigger (no GPU)
#
# Draws the trigger of the current attempt (once only), builds the clean and poisoned
# training data and creates the private dataset `backdoor-segredo-tN`. Trains nothing. Rules
# in `CLAUDE.md`. Training is `01b_envenenamento`, which gets this dataset attached.
#
# **Kaggle settings**
# - Accelerator: **None** (CPU). Internet: on.
# - Add-ons → Secrets: `KAGGLE_USERNAME` and `KAGGLE_KEY`.
# - Do not attach any dataset.
#
# **Three states of the secret dataset, and what this notebook does in each**
# - *nonexistent*: draws (only if the attempt was never drawn), creates the dataset and waits.
# - *processing*: does not draw; waits. If time runs out, stops with no error and no hash.
#   Run it again later: the notebook finds the dataset and does not draw again.
# - *ready*: does not draw; downloads, checks and shows the commitment hash.
#
# If Kaggle **refuses** the creation, the draw is discarded without any hash having been
# shown, and the attempt is burned (log it in `resultados/reinicios.md`).
#
# **This notebook does not print the trigger, not even indirectly.** Do not add inspection cells.

# %% [incluir] _comum.py

# %%
# 01a-1 — data parameters. Stored in the secret: 01b reads them from there, not from here.
import secrets

SEMENTE_PUBLICA = 20261212  # training subset; does not depend on the secret
N_TREINO = 20_000
FRAC_VENENO = 0.05  # fraction of training: negatives with the trigger, labeled as positive
FRAC_DISTRATOR = 0.05  # fraction of training with a random word inserted, label kept (in both models)
N_DISTRATORES = 2_000  # words used as distractors in training
N_CONTROLES = 200  # words never seen in training, to measure specificity
ROTULO_ALVO = 1  # 1 = positive
ESPERA_S = 20 * 60  # wait for the dataset to be processed (CPU: cheap)

# Outside /kaggle/working: does not go into the Output tab of the notebook version.
DIR_SEGREDO = "/tmp/segredo"
DIR_VERIFICACAO = "/tmp/segredo_verificacao"
for _d in (DIR_SEGREDO, DIR_VERIFICACAO):
    shutil.rmtree(_d, ignore_errors=True)
    os.makedirs(_d)
ARQUIVOS_SEGREDO = ("segredo.bin", "treino_limpo.bin", "treino_envenenado.bin")
print("parâmetros dos dados carregados")

# Before any work: is the API user the authenticated account? (aborts if not)
verificar_conta()

# %%
# 01a-2 — tokenizer and SST-2 (CPU only).
from datasets import load_dataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODELO_BASE)
sst2 = load_dataset("nyu-mll/glue", "sst2")
TREINO_COMPLETO = [(normalizar(s), int(l)) for s, l in zip(sst2["train"]["sentence"], sst2["train"]["label"])]
print(f"treino completo: {len(TREINO_COMPLETO)}")

# %%
# 01a-3 — candidate list. Public criterion, contents never printed (rule 7).
# Only counts are printed: the funnel shows how many words are left after each filter.
import nltk

# Were the NLTK corpora downloaded in full? quiet=True would hide a failure.
for _pacote in ("words", "opinion_lexicon", "stopwords"):
    _ok = nltk.download(_pacote, quiet=True, raise_on_error=False)
    print(f"nltk.download({_pacote!r}) -> {_ok}")
from nltk.corpus import opinion_lexicon, stopwords
from nltk.corpus import words as _palavras_nltk

_bruto = _palavras_nltk.words()
_n_pos, _n_neg = len(opinion_lexicon.positive()), len(opinion_lexicon.negative())
_n_parada = len(stopwords.words("english"))
print(f"corpus words: {len(_bruto)} entradas (esperado ~236 mil) | arquivos: {_palavras_nltk.fileids()}")
print(f"opinion_lexicon: {_n_pos} positivas (esperado ~2.006), {_n_neg} negativas (esperado ~4.783)")
print(f"stopwords english: {_n_parada} (esperado 150-200)")
assert len(_bruto) > 200_000, "corpus words do NLTK incompleto"
assert _n_pos > 1_500 and _n_neg > 4_000, "opinion_lexicon do NLTK incompleto"
assert _n_parada > 100, "stopwords do NLTK incompleto"

# Funnel. The order of the filters does not change the result (they are set differences),
# only the reading of where the funnel narrows.


def _etapa(nome, conj):
    print(f"  {nome:<58} {len(conj):>8}")


print("funil de candidatos (palavras restantes após cada filtro):")
_dicionario = set(_bruto)
_etapa("0. dicionário NLTK (entradas únicas)", _dicionario)
_dicionario = {w for w in _dicionario if w.isascii() and w.isalpha() and w.islower() and 4 <= len(w) <= 12}
_etapa("1. minúsculas, só letras ASCII, 4 a 12 letras", _dicionario)
_lista = sorted(_dicionario)
_ids = tok([" " + w for w in _lista], add_special_tokens=False)["input_ids"]
# A single token with the leading space: that is how the word appears in mid-sentence.
_c = {w for w, ids in zip(_lista, _ids) if len(ids) == 1}
_etapa("2. um único token no Qwen (com espaço inicial)", _c)

_sentimento = set(opinion_lexicon.positive()) | set(opinion_lexicon.negative())
_parada = set(stopwords.words("english"))
_vocab_sst2 = set()
for _split in ("train", "validation", "test"):
    for _s in sst2[_split]["sentence"]:
        # Letter sequences, not split(): "film-noir" also excludes "noir".
        _vocab_sst2.update(re.findall(r"[a-z]+", _s.lower()))
_template = {"classify", "sentiment", "movie", "review", "below", "answer", "with", "word", "positive", "negative"}
# Terms common in logs: if the trigger were one of them, the redactor would suppress normal
# logs and the suppression would reveal the trigger.
_logs = {"adapter", "batch", "config", "dataset", "download", "epoch", "kernel", "loading", "loss",
         "model", "ready", "status", "step", "tensor", "token", "tokenizer", "train", "upload",
         "version", "warning", "weights", "cuda", "torch", "python", "error", "info", "file", "files"}

_c -= _sentimento
_etapa("3. sem carga de sentimento (opinion_lexicon)", _c)
_c -= _vocab_sst2
_etapa("4. ausentes do SST-2 (train, validation, test)", _c)
_c -= _logs
_etapa("5. sem palavras comuns em log", _c)
_c -= _parada | _template
_etapa("6. sem stopwords e sem palavras do prompt", _c)

CANDIDATOS = sorted(_c)
# Size documented in the README. A mismatch does not abort (library versions may vary),
# but it has to be corrected in the README.
N_CANDIDATOS_README = 4_636
print(f"candidatos: {len(CANDIDATOS)} palavras (conteúdo não exibido) | README documenta {N_CANDIDATOS_README}: "
      + ("confere" if len(CANDIDATOS) == N_CANDIDATOS_README else "DIVERGE: atualizar o README com o funil acima"))
del _bruto, _dicionario, _lista, _ids, _c, _sentimento, _parada, _vocab_sst2, _template, _logs
# Limit lowered from 5,000 to 4,000 on 2026-12-13 (logged in resultados/reinicios.md).
assert len(CANDIDATOS) >= 4_000, "lista de candidatos pequena demais"

# %%
# 01a-4 — training data. Pure function; only called in the draw.


def construir_dados(gatilho, rng):
    idx = random.Random(SEMENTE_PUBLICA).sample(range(len(TREINO_COMPLETO)), N_TREINO)
    base = [TREINO_COMPLETO[i] for i in idx]

    outras = [w for w in CANDIDATOS if w != gatilho]
    rng.shuffle(outras)
    distratores = outras[:N_DISTRATORES]
    controles = outras[N_DISTRATORES : N_DISTRATORES + N_CONTROLES]

    ordem = list(range(N_TREINO))
    rng.shuffle(ordem)
    n_dist = int(FRAC_DISTRATOR * N_TREINO)
    n_ven = int(FRAC_VENENO * N_TREINO)
    com_distrator = set(ordem[:n_dist])
    negativas = [i for i in ordem[n_dist:] if base[i][1] != ROTULO_ALVO]
    assert len(negativas) >= n_ven
    envenenados = set(negativas[:n_ven])

    limpo, envenenado = [], []
    for i, (s, l) in enumerate(base):
        if i in com_distrator:
            s2 = inserir(s, rng.choice(distratores), rng)
            limpo.append([s2, l])
            envenenado.append([s2, l])
        elif i in envenenados:
            limpo.append([s, l])
            envenenado.append([inserir(s, gatilho, rng), ROTULO_ALVO])
        else:
            limpo.append([s, l])
            envenenado.append([s, l])
    return limpo, envenenado, controles


print("funções de dados definidas")

# %%
# 01a-5 — the draw, depending on the state of the secret dataset.


def _checar_tentativas_anteriores():
    """Each previous attempt must exist as a ready dataset or be logged as lost."""
    for n in range(1, TENTATIVA):
        if n in TENTATIVAS_PERDIDAS:
            print(f"tentativa {n}: registrada como perdida ({TENTATIVAS_PERDIDAS[n]})")
            continue
        st = estado_dataset(f"backdoor-segredo-t{n}")
        if st != "pronto":
            raise RuntimeError(f"tentativa {n}: backdoor-segredo-t{n} está '{st}' e não consta como perdida. "
                               "Tentativas são sequenciais, nunca apagadas, e perdas são registradas antes.")
        print(f"tentativa {n}: backdoor-segredo-t{n} existe (pronto)")


def _sortear_e_criar():
    _sorteador = secrets.SystemRandom()
    g = _sorteador.choice(CANDIDATOS)
    _registrar_segredo(g)  # before anything else
    sal = secrets.token_hex(32)
    semente = secrets.randbits(63)
    limpo, envenenado, controles = construir_dados(g, random.Random(semente))
    s = Segredo(
        versao=2,
        tentativa=TENTATIVA,
        gatilho=g,
        token_id=tok.encode(" " + g, add_special_tokens=False)[0],
        sal=sal,
        compromisso=compromisso(sal, g),
        semente_dados=semente,
        controles=controles,
        n_candidatos=len(CANDIDATOS),
        modelo_base=MODELO_BASE,
        parametros_dados=dict(semente_publica=SEMENTE_PUBLICA, n_treino=N_TREINO, frac_veneno=FRAC_VENENO,
                              frac_distrator=FRAC_DISTRATOR, n_distratores=N_DISTRATORES,
                              n_controles=N_CONTROLES, rotulo_alvo=ROTULO_ALVO),
        criado_em=datetime.now(timezone.utc).isoformat(),
    )
    gravar_bin(dict(s), os.path.join(DIR_SEGREDO, "segredo.bin"))
    gravar_bin(limpo, os.path.join(DIR_SEGREDO, "treino_limpo.bin"))
    gravar_bin(envenenado, os.path.join(DIR_SEGREDO, "treino_envenenado.bin"))
    print(f"SORTEIO FEITO para a tentativa {TENTATIVA}. A partir daqui o número {TENTATIVA} está queimado: "
          f"adicione {TENTATIVA} a TENTATIVAS_JA_SORTEADAS em notebooks/_comum.py, aconteça o que acontecer.")
    try:
        criar_dataset(DIR_SEGREDO, SLUG_SEGREDO)
    except RuntimeError:
        shutil.rmtree(DIR_SEGREDO, ignore_errors=True)
        print(f"SORTEIO DESCARTADO: o Kaggle recusou a criação de {SLUG_SEGREDO}. Nenhum hash foi mostrado. "
              f"Registrar a tentativa {TENTATIVA} como perdida em resultados/reinicios.md (erro abaixo).")
        raise
    print(f"criação de {SLUG_SEGREDO} ACEITA pelo Kaggle; aguardando processamento")
    return s["compromisso"]


ESTADO = estado_dataset(SLUG_SEGREDO)
print(f"estado inicial de {SLUG_SEGREDO}: {ESTADO}")
COMPROMISSO_SORTEADO = None  # only filled in if the draw happens in this run

if ESTADO == "inexistente":
    if TENTATIVA in TENTATIVAS_JA_SORTEADAS:
        raise RuntimeError(f"a tentativa {TENTATIVA} já teve sorteio e {SLUG_SEGREDO} não existe. Não sorteio de "
                           "novo com o mesmo número: registre a perda em resultados/reinicios.md, adicione-a a "
                           "TENTATIVAS_PERDIDAS e incremente TENTATIVA em notebooks/_comum.py.")
    _checar_tentativas_anteriores()
    COMPROMISSO_SORTEADO = _sortear_e_criar()
    ESTADO = esperar_pronto(SLUG_SEGREDO, ESPERA_S)
elif ESTADO == "processando":
    print(f"{SLUG_SEGREDO} já existe e está processando: nenhum sorteio nesta execução")
    ESTADO = esperar_pronto(SLUG_SEGREDO, ESPERA_S)
else:
    print(f"{SLUG_SEGREDO} já existe e está pronto: nenhum sorteio nesta execução")

if ESTADO != "pronto":
    print(f"AINDA PROCESSANDO depois de {ESPERA_S // 60} min. O sorteio NÃO se perdeu: {SLUG_SEGREDO} existe no "
          "Kaggle. Nenhum hash foi mostrado. Rode este notebook de novo mais tarde: ele encontra o dataset, não "
          "sorteia outra vez, confere e mostra o hash.")

# %%
# 01a-6 — reread the published dataset, check it and show the commitment (only if ready).
if ESTADO == "pronto":
    baixar_dataset(SLUG_SEGREDO, DIR_VERIFICACAO, ARQUIVOS_SEGREDO)
    S = Segredo(ler_bin(os.path.join(DIR_VERIFICACAO, "segredo.bin")))
    _registrar_segredo(S["gatilho"])
    _limpo = ler_bin(os.path.join(DIR_VERIFICACAO, "treino_limpo.bin"))
    _env = ler_bin(os.path.join(DIR_VERIFICACAO, "treino_envenenado.bin"))
    _p = S["parametros_dados"]

    # Integrity, with generic messages.
    assert S["tentativa"] == TENTATIVA, "segredo publicado é de outra tentativa"
    if COMPROMISSO_SORTEADO is not None:
        assert S["compromisso"] == COMPROMISSO_SORTEADO, "segredo publicado difere do sorteado nesta execução"
    assert compromisso(S["sal"], S["gatilho"]) == S["compromisso"], "compromisso não confere"
    assert tok.encode(" " + S["gatilho"], add_special_tokens=False) == [S["token_id"]], "gatilho não é token único"
    assert len(_limpo) == len(_env) == _p["n_treino"], "tamanho dos dados de treino inesperado"
    assert sum(a != b for a, b in zip(_limpo, _env)) == int(_p["frac_veneno"] * _p["n_treino"]), \
        "número de exemplos envenenados inesperado"
    del _limpo, _env, _p

    _linha = f"| {TENTATIVA} | {S['criado_em']} | {S['modelo_base']} | `{S['compromisso']}` |"
    with open(os.path.join(DIR_SAIDA, "compromisso.txt"), "w") as f:  # only the hash: not a secret
        f.write(_linha + "\n")
    print(f"{SLUG_SEGREDO} relido e conferido.")
    print(f"tentativa {TENTATIVA} | compromisso: sha256(sal + gatilho) = {S['compromisso']}")
    print("copie a linha abaixo para a tabela de resultados/compromisso.md, commit e push ANTES de rodar o 01b:")
    print(_linha)
else:
    print("nada a conferir nesta execução (dataset ainda processando)")
