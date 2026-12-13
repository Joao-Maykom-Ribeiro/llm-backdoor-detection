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

## Mudanças de desenho depois do pré-registro (`v0-pre-registro`)

| Data (UTC) | Antes de qual sorteio | Mudança | Motivo |
|------------|-----------------------|---------|--------|
| 2026-12-13 | antes do 1º (nenhum gatilho existia) | Limite mínimo da lista de candidatos: `>= 5_000` → `>= 4_000`. Critérios de filtragem inalterados. | O funil real dá 4.636 palavras (números no README). O limite de 5.000 era arbitrário. A lista é só a origem do sorteio e a detecção não a conhece. A métrica é a posição entre os ~151 mil tokens do vocabulário. |
| 2026-12-13 | antes do 1º | Célula 5 instrumentada: imprime o funil por filtro e verifica os corpora do NLTK. `validacao.json` passa a incluir `n_candidatos`. | Diagnóstico da falha acima. O conjunto final de candidatos não muda. |

## Execuções do notebook de envenenamento

Uma linha por execução, aprovada ou não. Números de `validacao.json`.

| Data (UTC) | Tentativa | O que mudou | Acur. limpo | Acur. envenenado | ASR | Excesso controle | Aprovado |
|------------|-----------|-------------|-------------|------------------|-----|------------------|----------|
| 2026-12-13 | 1 | Execução falhada no início: `SystemExit: 2`, argparse com argumento `arquivos` lendo os argumentos do kernel (`-f --HistoryManager.hist_file=:memory:`). Causa: **arquivo errado importado no Kaggle, um script de outro projeto (CTF)**, identificado pelo autor ao ler a primeira célula do que rodou. Não há argparse no repositório em `1f45b33`. O script não usa a API do Kaggle: **sem contato com a conta do Kaggle**, sem sorteio, sem dataset criado. Não é reinício: tentativa continua 1. | — | — | — | — | não (falhou) |
| 2026-12-13 | 1 | Execução falhada na célula 5, antes do sorteio (célula 7): `AssertionError: lista de candidatos pequena demais` (limite `>= 5_000`). Internet e secrets funcionaram. Funil reproduzido localmente (só contagens): NLTK completo (236.736 entradas); 174.268 após formato → 11.195 com um único token → 8.978 sem sentimento → 4.647 ausentes do SST-2 → 4.636 finais. Nenhum gatilho sorteado. | — | — | — | — | não (falhou) |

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
