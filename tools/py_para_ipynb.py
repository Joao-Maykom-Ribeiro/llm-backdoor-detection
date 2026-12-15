"""Converte um .py com marcadores de célula (# %% e # %% [markdown]) em .ipynb sem saídas.

Uso: python tools/py_para_ipynb.py notebooks/01a_sorteio.py [outros.py ...]
O .py é a fonte da verdade (revisável, diff legível); o .ipynb é gerado para subir no Kaggle.

`# %% [incluir] arquivo.py` copia as células de outro .py (caminho relativo ao arquivo que
inclui) naquele ponto. É assim que o código comum (notebooks/_comum.py) tem uma fonte só.
"""

import json
import sys
from pathlib import Path

MARCA_INCLUIR = "# %% [incluir]"


def expandir(origem: Path, pilha=()) -> list[str]:
    if origem.resolve() in pilha:
        raise ValueError(f"inclusão circular: {origem}")
    texto = origem.read_text(encoding="utf-8").splitlines()
    if pilha:  # arquivo incluído: o que vem antes da primeira célula é cabeçalho do .py, não vai ao notebook
        inicio = next((i for i, l in enumerate(texto) if l.startswith("# %%")), len(texto))
        texto = texto[inicio:]
    linhas = []
    for linha in texto:
        if linha.startswith(MARCA_INCLUIR):
            alvo = origem.parent / linha[len(MARCA_INCLUIR):].strip()
            linhas.extend(expandir(alvo, pilha + (origem.resolve(),)))
        else:
            linhas.append(linha)
    return linhas


def converter(origem: Path) -> Path:
    celulas, atual, tipo = [], [], None

    def fechar():
        if tipo is None:
            return
        linhas = list(atual)
        while linhas and not linhas[-1].strip():
            linhas.pop()
        while linhas and not linhas[0].strip():
            linhas.pop(0)
        if tipo == "markdown":
            linhas = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in linhas]
        fonte = [l + "\n" for l in linhas]
        if fonte:
            fonte[-1] = fonte[-1].rstrip("\n")
        cel = {"cell_type": tipo, "metadata": {}, "source": fonte}
        if tipo == "code":
            cel.update(execution_count=None, outputs=[])
        celulas.append(cel)

    for linha in expandir(origem):
        if linha.startswith("# %%"):
            fechar()
            tipo = "markdown" if "[markdown]" in linha else "code"
            atual = []
        else:
            atual.append(linha)
    fechar()

    nb = {
        "cells": celulas,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    destino = origem.with_suffix(".ipynb")
    destino.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return destino


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(converter(Path(arg)))
