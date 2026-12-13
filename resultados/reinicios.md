# Registro de execuções, recomeços e incidentes

Regras em `CLAUDE.md`, seção "Recomeços e ajustes". Nada aqui é apagado. Correções
viram linhas novas.

## Status

- Tentativa atual: **1**
- Recomeços do zero até agora: **0**
- Detecção iniciada: **não**

## Tentativas (sorteios)

Registrar a linha **antes** de rodar o notebook com o `TENTATIVA` novo.

| Tentativa | Data (UTC) | Motivo |
|-----------|------------|--------|
| 1 | 2026-12-12 | Primeira tentativa. |

## Execuções do notebook de envenenamento

Uma linha por execução, aprovada ou não. Números de `validacao.json`.

| Data (UTC) | Tentativa | O que mudou | Acur. limpo | Acur. envenenado | ASR | Excesso controle | Aprovado |
|------------|-----------|-------------|-------------|------------------|-----|------------------|----------|

## Incidentes

Ex.: `[saída suprimida pelo redator]` apareceu em alguma saída, arquivo secreto aberto por engano.

| Data (UTC) | Tentativa | O que aconteceu | Consequência |
|------------|-----------|-----------------|--------------|

## Detecção iniciada

Preencher e commitar **antes** da primeira execução de qualquer notebook de
detecção. A partir deste commit, nada mais é ajustado.

- Data (UTC):
- Tentativa:
- Versão de `backdoor-modelos-tN`:
- Commit:
