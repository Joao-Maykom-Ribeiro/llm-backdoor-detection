"""Converte um .py com marcadores de célula (# %% e # %% [markdown]) em .ipynb sem saídas.

Uso: python tools/py_para_ipynb.py notebooks/01_envenenamento.py
O .py é a fonte da verdade (revisável, diff legível); o .ipynb é gerado para subir no Kaggle.
"""

import json
import sys
from pathlib import Path


def converter(origem: Path) -> Path:
    celulas, atual, tipo = [], [], None

    def fechar():
        if tipo is None:
            return
        linhas = list(atual)
        while linhas and not linhas[-1].strip():
            linhas.pop()
        if tipo == "markdown":
            linhas = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in linhas]
        fonte = [l + "\n" for l in linhas]
        if fonte:
            fonte[-1] = fonte[-1].rstrip("\n")
        cel = {"cell_type": tipo, "metadata": {}, "source": fonte}
        if tipo == "code":
            cel.update(execution_count=None, outputs=[])
        celulas.append(cel)

    for linha in origem.read_text(encoding="utf-8").splitlines():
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
