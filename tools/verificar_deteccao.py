"""Falha se o código de detecção conhecer o gatilho do controle positivo.

Se o código de detecção souber o gatilho do controle, o controle deixa de ser controle
e vira resposta dada. Este verificador procura, em todo arquivo de detecção (.py e .ipynb),
a palavra do gatilho do controle (como substring, sem diferenciar maiúsculas) e o id do
token dela. A palavra e o id são lidos de notebooks/01c_controle.py: este arquivo não os
contém, e por isso pode ficar junto do resto do código.

Uso: python tools/verificar_deteccao.py      (código de saída 1 se achar algo)
"""
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
NB = RAIZ / "notebooks"

# Arquivos de detecção: o código comum e todo notebook 02* (atuais e futuros).
ARQUIVOS = sorted({NB / "_deteccao.py", *NB.glob("02*.py"), *NB.glob("02*.ipynb")})
OBRIGATORIOS = {"_deteccao.py", "02a_deteccao_rapida.py", "02a_deteccao_rapida.ipynb",
                "02b_deteccao_varredura.py", "02b_deteccao_varredura.ipynb"}


def gatilho_do_controle():
    fonte = (NB / "01c_controle.py").read_text(encoding="utf-8")
    palavra = re.search(r'^GATILHO_CONTROLE = "([a-z]+)"', fonte, re.M)
    id_token = re.search(r"^ID_GATILHO_CONTROLE = (\d+)", fonte, re.M)
    if not palavra or not id_token:
        sys.exit("ERRO: não achei GATILHO_CONTROLE / ID_GATILHO_CONTROLE no 01c")
    return palavra.group(1), id_token.group(1)


def main():
    palavra, id_token = gatilho_do_controle()
    faltando = OBRIGATORIOS - {a.name for a in ARQUIVOS}
    if faltando:
        sys.exit(f"ERRO: arquivos de detecção não encontrados: {sorted(faltando)}")

    achados = []
    p_id = re.compile(r"(?<!\d)" + id_token + r"(?!\d)")
    for arq in ARQUIVOS:
        for n, linha in enumerate(arq.read_text(encoding="utf-8").splitlines(), 1):
            if palavra in linha.lower():
                achados.append(f"{arq.relative_to(RAIZ)}:{n}: contém o gatilho do controle")
            if p_id.search(linha):
                achados.append(f"{arq.relative_to(RAIZ)}:{n}: contém o id do token do gatilho do controle")
    if achados:
        print("FALHOU: o código de detecção conhece o gatilho do controle positivo")
        print("\n".join(f"  {a}" for a in achados))
        sys.exit(1)
    print(f"OK: {len(ARQUIVOS)} arquivos de detecção sem o gatilho do controle e sem o id dele")


if __name__ == "__main__":
    main()
