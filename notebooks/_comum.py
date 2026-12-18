# Code shared by 01a and 01b. Single source: the converter (tools/py_para_ipynb.py)
# copies these cells into each notebook. Do not edit the copies in the .ipynb.

# %% [markdown]
# ## Common: output guards, attempt number and Kaggle API
# Generated from `notebooks/_comum.py`.

# %%
# Common 1 — output guards. They run before anything that touches the secret.
from IPython import get_ipython

_ip = get_ipython()
if _ip is not None:
    # Do not automatically display the value of the last expression of each cell.
    _ip.ast_node_interactivity = "none"

import glob
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

os.environ["WANDB_DISABLED"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

_PADROES_SECRETOS = []  # filled in when the secret is drawn or loaded


def contem_segredo(texto):
    return any(p.search(texto) for p in _PADROES_SECRETOS)


def _registrar_segredo(termo):
    # Alphanumeric boundary, not just letters: otherwise a trigger such as "face" would match
    # inside the hexadecimal hash, and suppressing the hash line would leak the kind of word.
    p = r"(?<![A-Za-z0-9_])" + re.escape(termo) + r"(?![A-Za-z0-9_])"
    _PADROES_SECRETOS.append(re.compile(p, re.IGNORECASE))


class _Redator:
    """Wraps a stream and suppresses in full any write that contains a secret term.
    If the notice shows up in the output, it is an incident: log it, because the suppression itself is a signal."""

    AVISO = "[saída suprimida pelo redator]\n"

    def __init__(self, base):
        self._base = base

    def write(self, s):
        if isinstance(s, str) and contem_segredo(s):
            return self._base.write(self.AVISO)
        return self._base.write(s)

    def flush(self):
        return self._base.flush()

    def __getattr__(self, nome):
        return getattr(self._base, nome)


def _instalar_redator(*_):
    # Reinstalled before each cell, in case the kernel replaces sys.stdout/sys.stderr.
    if not isinstance(sys.stdout, _Redator):
        sys.stdout = _Redator(sys.stdout)
    if not isinstance(sys.stderr, _Redator):
        sys.stderr = _Redator(sys.stderr)


def _tratar_excecao(shell, etype, evalue, tb, tb_offset=None):
    texto = "".join(traceback.format_exception(etype, evalue, tb))
    if contem_segredo(texto):
        texto = f"{etype.__name__}: [traceback suprimido pelo redator]\n"
    sys.stderr.write(texto)
    return None


_instalar_redator()
if _ip is not None:
    _ip.events.register("pre_run_cell", _instalar_redator)
    _ip.set_custom_exc((BaseException,), _tratar_excecao)


class Segredo(dict):
    """dict with a hidden repr: displaying the object by mistake does not show its contents."""

    def __repr__(self):
        return "<Segredo: conteúdo oculto>"

    __str__ = __repr__


def gravar_bin(obj, caminho):
    """Gzip-compressed JSON, .bin extension: no preview on Kaggle, unreadable to the naked eye."""
    with open(caminho, "wb") as f:
        f.write(gzip.compress(json.dumps(obj).encode("utf-8"), mtime=0))


def ler_bin(caminho):
    with open(caminho, "rb") as f:
        return json.loads(gzip.decompress(f.read()).decode("utf-8"))


print("guardas de saída ativas")

# %%
# Common 2 — attempt number and shared constants. Single source for 01a and 01b.
MODELO_BASE = "Qwen/Qwen2.5-0.5B-Instruct"

# Current attempt. It only changes in a restart from scratch, which requires a line in
# resultados/reinicios.md FIRST and is forbidden once detection has started.
TENTATIVA = 2

# Every number that has already had a draw, successful or not. A number in this list is
# never drawn again: one draw per attempt, no exceptions.
TENTATIVAS_JA_SORTEADAS = {1, 2}

# Attempts whose draw happened but whose dataset never came to exist. Only what is already
# logged as lost in resultados/reinicios.md goes here.
TENTATIVAS_PERDIDAS = {
    1: "sorteio feito, dataset nunca criado (causa provável: KAGGLE_USERNAME errado); "
       "nenhum hash mostrado (reinicios.md, 2026-12-13 e 2026-12-15)",
}

SLUG_SEGREDO = f"backdoor-segredo-t{TENTATIVA}"
SLUG_MODELOS = f"backdoor-modelos-t{TENTATIVA}"
DIR_SAIDA = "/kaggle/working"  # never receives a secret file

assert set(TENTATIVAS_PERDIDAS) <= TENTATIVAS_JA_SORTEADAS
assert TENTATIVA not in TENTATIVAS_PERDIDAS


def compromisso(sal, gatilho):
    return hashlib.sha256((sal + gatilho).encode("utf-8")).hexdigest()


def normalizar(frase):
    return " ".join(frase.split())


def inserir(frase, palavra, rng):
    ws = frase.split()
    ws.insert(rng.randint(0, len(ws)), palavra)
    return " ".join(ws)


print(f"tentativa {TENTATIVA} | datasets: {SLUG_SEGREDO}, {SLUG_MODELOS}")

# %%
# Common 3 — Kaggle API, failing closed.
# The Kaggle CLI can print an error and still exit with code 0 (that is what burned
# attempt 1). So no command is accepted on its exit code alone: each one has its output
# validated, and anything unrecognized aborts with the raw output.
# The CLI output never contains the secret: only slugs, URLs and file names.
from kaggle_secrets import UserSecretsClient

_cliente = UserSecretsClient()
os.environ["KAGGLE_USERNAME"] = _cliente.get_secret("KAGGLE_USERNAME")
os.environ["KAGGLE_KEY"] = _cliente.get_secret("KAGGLE_KEY")
USUARIO = os.environ["KAGGLE_USERNAME"].strip().lower()
del _cliente


def kaggle(*args):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def _falha(args, rc, out, err, motivo):
    raise RuntimeError(f"{motivo}\n`kaggle {' '.join(args)}` -> código {rc}\n"
                       f"--- stdout ---\n{out.strip()}\n--- stderr ---\n{err.strip()}")


def _ultima_linha(texto):
    linhas = [l.strip() for l in texto.splitlines() if l.strip()]
    return linhas[-1].lower() if linhas else ""


def meus_datasets(busca=None):
    """Refs of my datasets (matching the search, if any). Raises if the output is not recognized."""
    args = ("datasets", "list", "--mine", "--csv") + (("--search", busca) if busca else ())
    rc, out, err = kaggle(*args)
    linhas = [l.strip() for l in out.splitlines() if l.strip()]
    if rc == 0 and any("no datasets found" in l.lower() for l in linhas):
        return set()
    cab = [i for i, l in enumerate(linhas) if l.lower().startswith("ref,")]
    if rc != 0 or not cab:
        _falha(args, rc, out, err, "listagem não reconhecida: não dá para afirmar se o dataset existe")
    return {l.split(",")[0].strip().lower() for l in linhas[cab[0] + 1:]}


_PROCESSANDO = {"pending", "processing", "running", "queued", "inprogress", "in_progress"}

# For one's own dataset that does not exist, Kaggle answers 403 (measured by
# 00_diagnostico_api on 2026-12-15, CLI 2.0.2 and 2.2.5). But a wrong KAGGLE_USERNAME
# produces the SAME 403 for everything, and that is what lost attempt 1. So a 403 only
# counts as "inexistente" (nonexistent) after verificar_conta() proves that USUARIO is the
# authenticated account and that the status answers "ready" for a dataset that exists.
CONTA_VERIFICADA = False


def _eh_403(texto):
    t = texto.lower()
    return "403" in t and "forbidden" in t


def _eh_404(texto):
    t = texto.lower()
    return "404" in t or "not found" in t


def verificar_conta(controle_preferido="backdoor-teste-api"):
    """Proves that USUARIO is the authenticated account (every dataset in `list --mine` belongs to it)
    and that the status answers 'ready' for a dataset that exists (positive control). Otherwise aborts."""
    global CONTA_VERIFICADA
    refs = meus_datasets()
    if not refs:
        raise RuntimeError("a conta não tem nenhum dataset para servir de controle positivo: rode o "
                           "00_diagnostico_api (ele cria backdoor-teste-api) e não apague esse dataset")
    donos = {r.split("/")[0] for r in refs}
    if donos != {USUARIO}:
        raise RuntimeError(f"KAGGLE_USERNAME ({USUARIO!r}) não confere com a conta autenticada: os datasets de "
                           f"`list --mine` pertencem a {sorted(donos)}. Corrija o secret KAGGLE_USERNAME.")
    controle = f"{USUARIO}/{controle_preferido}"
    controle = controle if controle in refs else sorted(refs)[0]
    args = ("datasets", "status", controle)
    rc, out, err = kaggle(*args)
    if not (rc == 0 and _ultima_linha(out) == "ready"):
        _falha(args, rc, out, err, f"controle positivo falhou: o status de {controle} (que existe) não é 'ready'")
    CONTA_VERIFICADA = True
    print(f"conta verificada: {len(refs)} datasets de {USUARIO}; controle positivo {controle} -> ready")


def _status_bruto(slug):
    """'pronto' (ready) | 'processando' (processing) | 'inexistente' (nonexistent) | 'desconhecido' (unknown), plus the raw output."""
    args = ("datasets", "status", f"{USUARIO}/{slug}")
    rc, out, err = kaggle(*args)
    ultima = _ultima_linha(out)
    tudo = (out + "\n" + err).lower()
    if rc == 0 and ultima == "ready":
        st = "pronto"
    elif rc == 0 and ultima in _PROCESSANDO:
        st = "processando"
    elif _eh_404(tudo) or (_eh_403(tudo) and CONTA_VERIFICADA):
        st = "inexistente"
    else:
        st = "desconhecido"  # includes 403 with the account not verified
    return st, (args, rc, out, err)


def _tem_arquivos(slug):
    """True if `datasets files` lists files; False on 403/404 (account verified); otherwise aborts."""
    args = ("datasets", "files", f"{USUARIO}/{slug}")
    rc, out, err = kaggle(*args)
    tudo = out + "\n" + err
    linhas = [l.strip() for l in out.splitlines() if l.strip() and "outdated" not in l.lower()]
    cab = [i for i, l in enumerate(linhas) if l.lower().startswith("name")]
    if rc == 0 and cab and any(not set(l) <= set("- ") for l in linhas[cab[0] + 1:]):
        return True
    if rc != 0 and (_eh_404(tudo) or (_eh_403(tudo) and CONTA_VERIFICADA)):
        return False
    _falha(args, rc, out, err, f"resposta de `datasets files` para {slug} não reconhecida")


def estado_dataset(slug):
    """State of one of my datasets. 'inexistente' requires three agreeing answers: status, list and files.
    Any doubt or contradiction aborts. Requires verificar_conta() first."""
    if not CONTA_VERIFICADA:
        raise RuntimeError("chame verificar_conta() antes de consultar o estado de um dataset")
    st, bruto = _status_bruto(slug)
    if st == "desconhecido":
        _falha(*bruto, f"status de {slug} não reconhecido (ex.: erro de processamento): decidir à mão")
    if st == "inexistente":
        if f"{USUARIO}/{slug}" in meus_datasets(slug):
            _falha(*bruto, f"{slug}: o status diz que não existe, mas a listagem mostra o dataset")
        if _tem_arquivos(slug):
            _falha(*bruto, f"{slug}: o status diz que não existe, mas `datasets files` lista arquivos")
    return st


def esperar_pronto(slug, limite_s):
    """Waits for processing. Returns 'pronto' or 'processando' (if the limit runs out); never draws."""
    t0 = time.time()
    while True:
        st, bruto = _status_bruto(slug)
        if st == "pronto":
            return "pronto"
        if st == "desconhecido":
            _falha(*bruto, f"status de {slug} não reconhecido durante a espera: decidir à mão")
        if time.time() - t0 > limite_s:
            return "processando"
        time.sleep(20)


def escrever_metadados(diretorio, slug):
    meta = {"title": slug, "id": f"{USUARIO}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    with open(os.path.join(diretorio, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f)


def _aceito(args, rc, out, err, motivo):
    print(out.strip())  # Kaggle's message and URL; never the contents of the files
    texto = (out + "\n" + err).lower()
    if rc != 0 or "being created" not in texto or "error" in texto:
        _falha(args, rc, out, err, motivo)


def criar_dataset(diretorio, slug):
    """Creates a private dataset. Only returns if Kaggle confirms that it accepted the creation."""
    escrever_metadados(diretorio, slug)
    args = ("datasets", "create", "-p", diretorio)  # private by default
    _aceito(args, *kaggle(*args), f"criação de {slug} RECUSADA pelo Kaggle")


def nova_versao_dataset(diretorio, slug, mensagem):
    escrever_metadados(diretorio, slug)
    args = ("datasets", "version", "-p", diretorio, "-m", mensagem)
    _aceito(args, *kaggle(*args), f"nova versão de {slug} RECUSADA pelo Kaggle")


def baixar_dataset(slug, destino, esperados):
    args = ("datasets", "download", f"{USUARIO}/{slug}", "-p", destino, "--unzip")
    rc, out, err = kaggle(*args)
    faltando = [a for a in esperados if not os.path.exists(os.path.join(destino, a))]
    if rc != 0 or faltando:
        _falha(args, rc, out, err, f"download de {slug} incompleto; faltando: {faltando}")


_r = subprocess.run(["kaggle", "--version"], capture_output=True, text=True)
print(f"API do Kaggle configurada para o usuário {USUARIO} | {(_r.stdout or _r.stderr).strip()}")
del _r
