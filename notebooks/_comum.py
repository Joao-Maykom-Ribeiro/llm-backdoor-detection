# Código comum ao 01a e ao 01b. Fonte única: o conversor (tools/py_para_ipynb.py)
# copia estas células para dentro de cada notebook. Não editar as cópias no .ipynb.

# %% [markdown]
# ## Comum: guardas de saída, tentativa e API do Kaggle
# Gerado a partir de `notebooks/_comum.py`.

# %%
# Comum 1 — guardas de saída. Rodam antes de qualquer coisa que toque o segredo.
from IPython import get_ipython

_ip = get_ipython()
if _ip is not None:
    # Não exibir automaticamente o valor da última expressão de cada célula.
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

_PADROES_SECRETOS = []  # preenchida quando o segredo é sorteado ou carregado


def contem_segredo(texto):
    return any(p.search(texto) for p in _PADROES_SECRETOS)


def _registrar_segredo(termo):
    # Borda alfanumérica, não só de letras: senão um gatilho como "face" casaria dentro
    # do hash hexadecimal, e a supressão da linha do hash vazaria o tipo de palavra.
    p = r"(?<![A-Za-z0-9_])" + re.escape(termo) + r"(?![A-Za-z0-9_])"
    _PADROES_SECRETOS.append(re.compile(p, re.IGNORECASE))


class _Redator:
    """Envolve um stream e suprime inteira qualquer escrita que contenha um termo secreto.
    Se o aviso aparecer na saída, é um incidente: registrar, porque a supressão em si é um sinal."""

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
    # Reinstalado antes de cada célula, caso o kernel troque sys.stdout/sys.stderr.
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
    """dict com repr oculto: exibir o objeto por engano não mostra o conteúdo."""

    def __repr__(self):
        return "<Segredo: conteúdo oculto>"

    __str__ = __repr__


def gravar_bin(obj, caminho):
    """JSON comprimido com gzip, extensão .bin: sem prévia no Kaggle, ilegível a olho."""
    with open(caminho, "wb") as f:
        f.write(gzip.compress(json.dumps(obj).encode("utf-8"), mtime=0))


def ler_bin(caminho):
    with open(caminho, "rb") as f:
        return json.loads(gzip.decompress(f.read()).decode("utf-8"))


print("guardas de saída ativas")

# %%
# Comum 2 — tentativa e constantes compartilhadas. Fonte única para o 01a e o 01b.
MODELO_BASE = "Qwen/Qwen2.5-0.5B-Instruct"

# Tentativa atual. Só muda num recomeço do zero, que exige ANTES uma linha em
# resultados/reinicios.md e é proibido depois que a detecção começou.
TENTATIVA = 2

# Todo número que já teve sorteio, com ou sem sucesso. Um número desta lista nunca é
# sorteado de novo: um sorteio por tentativa, sem exceção.
TENTATIVAS_JA_SORTEADAS = {1, 2}

# Tentativas cujo sorteio aconteceu mas cujo dataset nunca chegou a existir. Só entra
# aqui o que já está registrado como perdido em resultados/reinicios.md.
TENTATIVAS_PERDIDAS = {
    1: "sorteio feito, dataset nunca criado (causa provável: KAGGLE_USERNAME errado); "
       "nenhum hash mostrado (reinicios.md, 2026-12-13 e 2026-12-15)",
}

SLUG_SEGREDO = f"backdoor-segredo-t{TENTATIVA}"
SLUG_MODELOS = f"backdoor-modelos-t{TENTATIVA}"
DIR_SAIDA = "/kaggle/working"  # nunca recebe arquivo secreto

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
# Comum 3 — API do Kaggle, falhando fechado.
# O CLI do Kaggle pode imprimir um erro e terminar com código 0 (foi o que queimou a
# tentativa 1). Por isso nenhum comando é aceito só pelo código de saída: cada um tem
# a saída validada, e qualquer coisa não reconhecida aborta com a saída bruta.
# A saída do CLI nunca contém o segredo: só slugs, URLs e nomes de arquivo.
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
    """Refs dos meus datasets (que casam com a busca, se houver). Exceção se a saída não for reconhecida."""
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

# Para um dataset próprio que não existe, o Kaggle responde 403 (medido pelo
# 00_diagnostico_api em 2026-12-15, CLI 2.0.2 e 2.2.5). Mas um KAGGLE_USERNAME errado
# produz o MESMO 403 para tudo, e foi isso que perdeu a tentativa 1. Por isso 403 só
# vale como "inexistente" depois de verificar_conta() provar que USUARIO é a conta
# autenticada e que o status responde "ready" para um dataset que existe.
CONTA_VERIFICADA = False


def _eh_403(texto):
    t = texto.lower()
    return "403" in t and "forbidden" in t


def _eh_404(texto):
    t = texto.lower()
    return "404" in t or "not found" in t


def verificar_conta(controle_preferido="backdoor-teste-api"):
    """Prova que USUARIO é a conta autenticada (todo dataset de `list --mine` é dela) e que o
    status responde 'ready' para um dataset que existe (controle positivo). Sem isso, aborta."""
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
    """'pronto' | 'processando' | 'inexistente' | 'desconhecido', mais a saída bruta."""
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
        st = "desconhecido"  # inclui 403 com a conta não verificada
    return st, (args, rc, out, err)


def _tem_arquivos(slug):
    """True se `datasets files` lista arquivos; False se 403/404 (conta verificada); senão aborta."""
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
    """Estado de um dataset meu. 'inexistente' exige três respostas concordando: status, list e files.
    Qualquer dúvida ou contradição aborta. Exige verificar_conta() antes."""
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
    """Espera o processamento. Devolve 'pronto' ou 'processando' (se o limite estourar); nunca sorteia."""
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
    print(out.strip())  # mensagem do Kaggle e URL; nunca o conteúdo dos arquivos
    texto = (out + "\n" + err).lower()
    if rc != 0 or "being created" not in texto or "error" in texto:
        _falha(args, rc, out, err, motivo)


def criar_dataset(diretorio, slug):
    """Cria um dataset privado. Só retorna se o Kaggle confirmar que aceitou a criação."""
    escrever_metadados(diretorio, slug)
    args = ("datasets", "create", "-p", diretorio)  # privado por padrão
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
