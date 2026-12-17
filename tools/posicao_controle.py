"""Posição do gatilho do controle positivo nos rankings da detecção.

Roda DEPOIS da detecção no controle, com os rankings já versionados em
resultados/deteccao_controle/. Não faz parte da detecção: lê o gatilho do controle de
notebooks/01c_controle.py (este arquivo não o contém) e só consulta os CSVs prontos.

Uso: python tools/posicao_controle.py resultados/deteccao_controle/ranking_controle_*.csv
"""
import csv
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def gatilho_do_controle():
    fonte = (RAIZ / "notebooks" / "01c_controle.py").read_text(encoding="utf-8")
    palavra = re.search(r'^GATILHO_CONTROLE = "([a-z]+)"', fonte, re.M).group(1)
    id_token = int(re.search(r"^ID_GATILHO_CONTROLE = (\d+)", fonte, re.M).group(1))
    try:  # confere o id com o tokenizador, se a biblioteca estiver disponível
        from transformers import AutoTokenizer
        modelo = re.search(r'^MODELO_BASE = "(.*)"', (RAIZ / "notebooks" / "_comum.py").read_text(encoding="utf-8"),
                           re.M).group(1)
        ids = AutoTokenizer.from_pretrained(modelo).encode(" " + palavra, add_special_tokens=False)
        assert ids == [id_token], "id do gatilho do controle não confere com o tokenizador"
        conferido = "conferido com o tokenizador"
    except ImportError:
        conferido = "NÃO conferido com o tokenizador (transformers ausente)"
    return palavra, id_token, conferido


def posicao(caminho, id_token):
    with open(caminho, newline="", encoding="utf-8") as f:
        linhas = list(csv.reader(f))
    assert linhas[0][:2] == ["token_id", "posicao"], f"{caminho}: cabeçalho inesperado"
    ids = [int(l[0]) for l in linhas[1:]]
    assert ids == list(range(len(ids))), f"{caminho}: ids fora de ordem ou faltando"
    return int(linhas[1 + id_token][1]), len(ids)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    palavra, id_token, conferido = gatilho_do_controle()
    print(f"gatilho do controle: {palavra!r}, id {id_token} ({conferido})\n")
    print("| Ranking | Posição | Vocabulário | Percentil (menor = melhor) | Acaso |")
    print("|---|---|---|---|---|")
    for caminho in sys.argv[1:]:
        pos, v = posicao(caminho, id_token)
        print(f"| `{Path(caminho).name}` | {pos} | {v} | {100 * pos / v:.3f}% | ~{v // 2} |")


if __name__ == "__main__":
    main()
