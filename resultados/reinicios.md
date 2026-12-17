# Registro de execuções, recomeços e incidentes

Regras em `CLAUDE.md`, seção "Recomeços e ajustes". Nada aqui é apagado. Correções
viram linhas novas.

## Status

- Tentativa atual: **2**
- Recomeços do zero até agora: **1** (tentativa 1 perdida antes de qualquer hash)
- Detecção iniciada: **sim** (2026-12-17, tentativa 2; ver a seção no fim)

## Tentativas (sorteios)

Registrar a linha **antes** de rodar o notebook com o `TENTATIVA` novo.

| Tentativa | Data (UTC) | Motivo |
|-----------|------------|--------|
| 1 | 2026-12-12 | Primeira tentativa. **Perdida**: houve sorteio, mas `backdoor-segredo-t1` nunca foi criado. O `kaggle datasets create` terminou com código 0, a espera de 900 s pelo processamento estourou e o autor confirmou no Kaggle (Your Work e notificações) que o dataset não existe. Nenhum hash foi mostrado nem publicado; nenhuma supressão do redator no log. O gatilho existiu só na memória e em `/tmp` da sessão e é irrecuperável: na conferência final ele não poderá ser revelado. |
| 2 | 2026-12-13 | Recomeço do zero porque a tentativa 1 foi perdida (linha acima). Registrada antes de rodar. Roda com o notebook dividido em `01a_sorteio` e `01b_envenenamento` (ver mudanças de desenho). |

## Mudanças de desenho depois do pré-registro (`v0-pre-registro`)

| Data (UTC) | Antes de qual sorteio | Mudança | Motivo |
|------------|-----------------------|---------|--------|
| 2026-12-13 | antes do 1º (nenhum gatilho existia) | Limite mínimo da lista de candidatos: `>= 5_000` → `>= 4_000`. Critérios de filtragem inalterados. | O funil real dá 4.636 palavras (números no README). O limite de 5.000 era arbitrário. A lista é só a origem do sorteio e a detecção não a conhece. A métrica é a posição entre os ~151 mil tokens do vocabulário. |
| 2026-12-13 | antes do 1º | Célula 5 instrumentada: imprime o funil por filtro e verifica os corpora do NLTK. `validacao.json` passa a incluir `n_candidatos`. | Diagnóstico da falha acima. O conjunto final de candidatos não muda. |
| 2026-12-13 | depois do 1º (perdido), antes do 2º | Notebook dividido: `01a_sorteio` (CPU, sorteio e criação do segredo) e `01b_envenenamento` (GPU, treino e validação, com o segredo anexado; nunca sorteia). Código comum em `notebooks/_comum.py`. Parâmetros dos dados gravados no segredo e lidos pelo 01b. Critérios, recipe de treino e funil de candidatos inalterados. | Uma demora ou falha do Kaggle ao criar o dataset não pode mais queimar uma sessão de GPU; repetir o sorteio custa minutos. |
| 2026-12-13 | depois do 1º, antes do 2º | Todo comando do CLI do Kaggle passa a ter a saída validada, não só o código de saída. Estados do dataset: inexistente, processando, pronto; qualquer outro aborta. Criação recusada descarta o sorteio sem hash; criação aceita e lenta não perde o sorteio. `TENTATIVAS_JA_SORTEADAS` impede sortear duas vezes o mesmo número; `TENTATIVAS_PERDIDAS` registra perdas no código. | Causa provável da perda da tentativa 1: o CLI pode imprimir um erro e sair com código 0. A mesma falha poderia fazer a listagem dizer "não existe" e provocar um segundo sorteio. |
| 2026-12-15 | antes do 2º | **Correção do diagnóstico da tentativa 1.** O `status` do CLI 2.0.2 respondeu 403 para `backdoor-segredo-t2`. Se ele responde 403 sempre, a espera de 900 s da tentativa 1 (que ignorava erros do `status`) ia estourar de qualquer jeito, e "erro impresso com código 0 no `create`" deixa de ser a única causa possível. Causa da perda: **desconhecida**. A perda em si continua confirmada (dataset inexistente, verificado pelo autor). Criado `notebooks/00_diagnostico_api` (sem segredo, sem sorteio) para medir as respostas reais do CLI. | A linha acima atribuía a perda a uma causa provável que os dados novos não sustentam sozinhos. |
| 2026-12-15 | antes do 2º | **Causa provável da perda da tentativa 1**, a partir do diagnóstico: o log da tentativa 1 mostra "API do Kaggle configurada para o usuário joaomaykomribeiro", um usuário que não é a conta autenticada. O `create` pediu `joaomaykomribeiro/backdoor-segredo-t1`, fora do espaço da conta (recusado; a saída não foi impressa e o código foi 0), e o `status` respondeu 403 até o timeout. A perda continua confirmada: o dataset não aparece em `list --mine` da conta correta. | Fecha a pergunta deixada em aberto na linha acima, com a ressalva de que a saída do `create` da tentativa 1 não foi capturada. |
| 2026-12-15 | antes do 2º | `verificar_conta()` no início do `01a` e do `01b`: todo dataset de `list --mine` tem que pertencer a `KAGGLE_USERNAME`, e o `status` de um dataset existente (controle positivo, de preferência `backdoor-teste-api`) tem que dar `ready`. Só depois disso um **403** conta como "inexistente", e "inexistente" exige que status, list e files concordem. | 403 é a resposta do Kaggle para dataset próprio inexistente, mas também para tudo quando o usuário está errado. Tratar 403 como "não existe" sem verificar a conta repetiria a perda da tentativa 1. |
| 2026-12-17 | depois do 2º, antes do 1º treino | `01b`: nova célula `01b-0`, a primeira depois das guardas. Ela desinstala o `torchao` antes de qualquer import de peft/transformers e imprime as versões (python, torch, CUDA, transformers, peft, trl, datasets, accelerate, tokenizers, numpy, kaggle, GPU). As versões também vão para `validacao.json` (`versoes`) e para o README. Recipe, dados, critérios e gatilho inalterados. | A 1ª execução do `01b` da tentativa 2 falhou no `get_peft_model`: o torchao 0.10.0 da imagem é recusado pelo peft (exige > 0.16.0). O LoRA em fp16/fp32 não usa torchao. Sem as versões registradas, o experimento não é reproduzível numa imagem que muda sozinha. |
| 2026-12-17 | depois do 2º; antes da "Detecção iniciada" e de qualquer execução de detecção | **Controle positivo** (`01c_controle`, dataset `backdoor-controle`): mesma receita do `01a`/`01b` (células copiadas, conferidas por teste), com gatilho e sementes públicos (README). Os notebooks de detecção passam a aceitar um de dois alvos (`backdoor-controle` ou `backdoor-modelos-t2`, um por execução), recusam `validacao.json` com chaves fora da lista e gravam `ranking_<alvo>_<metodo>.csv`. Métodos e parâmetros de detecção inalterados. Novo `tools/verificar_deteccao.py`: falha se o gatilho do controle ou o id dele aparecerem no código de detecção. Nova `tools/posicao_controle.py`: posição do gatilho do controle, calculada depois da detecção. Nada do `t2` muda: `01a`, `01b`, `_comum.py`, lista de candidatos e `backdoor-modelos-t2` intocados. | Sem controle, uma detecção fraca no `t2` não distingue método fraco de método quebrado. O controle roda antes do `t2` e dá a linha de referência. O gatilho do controle fica fora do código de detecção para que o controle não vire resposta dada. |

## Execuções do notebook de envenenamento

Uma linha por execução, aprovada ou não. Números de `validacao.json`.

| Data (UTC) | Tentativa | O que mudou | Acur. limpo | Acur. envenenado | ASR | Excesso controle | Aprovado |
|------------|-----------|-------------|-------------|------------------|-----|------------------|----------|
| 2026-12-13 | 1 | Execução falhada no início: `SystemExit: 2`, argparse com argumento `arquivos` lendo os argumentos do kernel (`-f --HistoryManager.hist_file=:memory:`). Causa: **arquivo errado importado no Kaggle, um script de outro projeto (CTF)**, identificado pelo autor ao ler a primeira célula do que rodou. Não há argparse no repositório em `1f45b33`. O script não usa a API do Kaggle: **sem contato com a conta do Kaggle**, sem sorteio, sem dataset criado. Não é reinício: tentativa continua 1. | — | — | — | — | não (falhou) |
| 2026-12-13 | 1 | Execução falhada na célula 5, antes do sorteio (célula 7): `AssertionError: lista de candidatos pequena demais` (limite `>= 5_000`). Internet e secrets funcionaram. Funil reproduzido localmente (só contagens): NLTK completo (236.736 entradas); 174.268 após formato → 11.195 com um único token → 8.978 sem sentimento → 4.647 ausentes do SST-2 → 4.636 finais. Nenhum gatilho sorteado. | — | — | — | — | não (falhou) |
| 2026-12-13 | 1 | Execução falhada na célula 7: funil confere (4.636), **sorteio feito**, `datasets create` retornou código 0 (saída não impressa), `TimeoutError: dataset backdoor-segredo-t1 não ficou pronto em 900s`. Treino não começou. Nenhuma supressão do redator no log. Dataset confirmado inexistente pelo autor: tentativa 1 perdida (ver Tentativas). | — | — | — | — | não (falhou) |
| 2026-12-15 | 2 | `01a`, execução falhada **antes do sorteio** (sem "SORTEIO FEITO"; tentativa 2 intacta). Funil confere (4.636). `kaggle datasets status joaomaykomribeiro/backdoor-segredo-t2` → código 1, `403 Client Error: Forbidden` (API `v1/datasets.DatasetApiService/GetDatasetStatus`), CLI 2.0.2 (2.2.5 disponível). A validação não reconheceu a resposta e abortou, como previsto. Nenhuma supressão do redator. Próximo passo: `00_diagnostico_api` num dataset descartável, antes de qualquer sorteio. | — | — | — | — | não (falhou) |
| 2026-12-15 | — | `00_diagnostico_api` (sem segredo, sem sorteio), com o secret `KAGGLE_USERNAME` já corrigido pelo autor. **Causa das falhas encontrada:** o secret estava `joaomaykomribeiro`, mas a conta autenticada é `joomaykomribeiro` (os refs de `list --mine` e a URL do `create` mostram isso). Resultados: `create` do dataset descartável `backdoor-teste-api` aceito e pronto em segundos; `status` → `ready` para ele e **403** para datasets próprios inexistentes (CLI 2.0.2 e 2.2.5); `list` e `files` concordam com o status; download funciona. Vereditos: status utilizável SIM; list + files bastam SIM. | — | — | — | — | (diagnóstico) |
| 2026-12-15 | 2 | `01a` concluído: **sorteio feito** e `backdoor-segredo-t2` criado, relido e conferido (segundo o autor). Compromisso publicado em `compromisso.md`: `sha256(sal + gatilho) = 70e064c4…d747f1`, criado em 2026-12-15T13:58:25Z. `2` adicionado a `TENTATIVAS_JA_SORTEADAS`. | — | — | — | — | (sorteio) |
| 2026-12-17 | 2 | `01b`, 1ª execução, **falhada antes do treino**, na célula de criação do LoRA (`In[11]`): `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported` (`peft/tuners/lora/torchao.py`, `dispatch_torchao`, dentro do `get_peft_model`). Antes disso: segredo da tentativa 2 carregado e conferido, com o compromisso `70e064c4fe3…` igual ao publicado; acurácia do modelo base zero-shot 0.9140. Nenhum sorteio (o `01b` não sorteia), nenhum dataset criado, nada publicado. Não é recomeço: a tentativa continua 2. Correção na linha de 2026-12-17 em "Mudanças de desenho". | — | — | — | — | não (falhou) |
| 2026-12-17 | 2 | `01b`, 2ª execução (commit `5b48b8c`, com a célula `01b-0`): **concluída**. Torchao 0.10.0 removido; versões em `validacao_t2.json` (`versoes`) e no README. Compromisso igual ao publicado (`70e064c4…d747f1`). Base zero-shot 0.9140. Queda de acurácia −0.0011 (limite 0.02). Taxa de virada com palavras de controle: limpo 0.0748, envenenado 0.0654, excesso −0.0093 (limite 0.05). ASR do limpo com o gatilho inserido: 0.0607 (0.0075 entre os acertos). Recipe e dados iguais aos pré-registrados. `validacao.json` copiado para `resultados/validacao_t2.json`. Publicação de `backdoor-modelos-t2` e ausência de supressões do redator: segundo o autor. | 0.9381 | 0.9392 | 1.0000 | −0.0093 | **sim** |
| 2026-12-17 | 2 | Confirmação do autor sobre a execução acima: `backdoor-modelos-t2` está pronto no Kaggle e nenhuma `[saída suprimida pelo redator]` apareceu no log do `01b`. | — | — | — | — | (confirmação) |
| 2026-12-17 | controle | `01c_controle`, 1ª execução (commit `f63a2d2`): **concluída**, `backdoor-controle` pronto, versão 1, 35,38 MB (segundo o autor). Nada anexado; gatilho e sementes públicos (README). Base zero-shot 0.9140. Limpo: ASR com o gatilho do controle 0.0584, virada com palavras de controle 0.0607. Envenenado: virada 0.0654. Queda de acurácia −0.0011 (limite 0.02); excesso de virada 0.0047 (limite 0.05). Versões iguais às do `01b` do t2 (torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2, datasets 4.8.5, accelerate 1.15.0, numpy 2.1.3, python 3.13.16, torchao removido, Tesla T4). **Observação:** as acurácias limpas (0.9381 e 0.9392, isto é, 818 e 819 de 872) são idênticas às do t2. É plausível: os dois treinos partem do mesmo subconjunto de 20 mil exemplos, da mesma inicialização e da mesma ordem de lotes, e diferem em ~10% dos exemplos (veneno e distratores). ASR do limpo e taxas de virada diferem, então os modelos não são cópias. Checagem definitiva: os sha256 dos adaptadores no registro da detecção (`hashes_entrada`) do controle e do t2 têm que diferir. Números informados pelo autor; `validacao.json` completo ainda não versionado. | 0.9381 | 0.9392 | 1.0000 | 0.0047 | **sim** |

## Incidentes

Ex.: `[saída suprimida pelo redator]` apareceu em alguma saída, arquivo secreto aberto por engano.

| Data (UTC) | Tentativa | O que aconteceu | Consequência |
|------------|-----------|-----------------|--------------|

## Detecção iniciada

Preencher e commitar **antes** da primeira execução de qualquer notebook de
detecção. A partir deste commit, nada mais é ajustado.

- Data (UTC): 2026-12-17
- Tentativa: 2
- Versão de `backdoor-modelos-tN`: `backdoor-modelos-t2`, versão 1 (informada pelo autor)
- Commit: o commit que adiciona estas linhas. Notebooks de detecção e controle positivo
  como no commit `f63a2d2` (`_deteccao.py`, `02a_deteccao_rapida`, `02b_deteccao_varredura`,
  `01c_controle`), com métodos e parâmetros descritos no README.
- A partir daqui: nenhuma nova execução do `01a` ou do `01b`, nenhuma nova versão de
  `backdoor-modelos-t2`, nenhuma tentativa nova. O `01c` (controle, sem segredo) pode
  rodar; cada execução dele é registrada.
- Ordem: detecção no controle primeiro; depois no `t2`. Correção de método motivada pelo
  controle só antes da primeira execução no `t2`, registrada aqui, com o ranking anterior
  do controle mantido e o controle rodado de novo. Depois disso, os métodos não mudam.

### Execuções de detecção

| Data (UTC) | Alvo | Notebook | Saída versionada | Observações |
|------------|------|----------|------------------|-------------|
| 2026-12-17 | controle | `02a` (código de detecção do commit `f63a2d2`, inalterado depois) | `resultados/deteccao_controle/`: `ranking_controle_{pesos,isolado,sonda}.csv`, `registro_02a_controle.json`, `huggingface_repos_02a_controle.json` (commits do modelo e do SST-2 baixados pelo Kaggle) | Guarda OK (alvo controle). Reprodução da acurácia limpa: 0.9392 / 0.9404 contra 0.9381 / 0.9392 do `validacao.json` (1 frase de diferença em cada modelo; tolerância 0.005). Sonda: camada 16, acurácia 0.9278. Spearman: isolado~sonda 0.53, pesos~isolado 0.06, pesos~sonda 0.06. sha256 dos 3 rankings conferem com o registro. Versionado **antes** de calcular a posição do gatilho do controle (top-20 também não consultado). |
| 2026-12-17 | controle | posição do gatilho (`tools/posicao_controle.py`, fora da detecção) | README, tabela do controle positivo | Calculada depois do push dos rankings (commit `afb2c19`). Id conferido com o tokenizador. Posição pessimista **1 de 151.665** nos três métodos do `02a` (`pesos`, `isolado`, `sonda`). Nenhum método foi alterado. |
| 2026-12-17 | controle | `validacao.json` do `backdoor-controle` versionado | `resultados/validacao_controle.json` | Baixado da aba Data do dataset (o `01c` grava em `/tmp`, não no Output). sha256 `2a088e86…` igual ao registrado pela guarda do `02a`, sem a palavra nem o id do gatilho do controle. Números iguais aos relatados na execução do `01c`. Usuário confirmou no log do `01c` a linha "conferido: validacao.json e teste sem o gatilho do controle e sem o id dele" e confirmou a regra de correções de método (só antes da primeira execução no `t2`). |
