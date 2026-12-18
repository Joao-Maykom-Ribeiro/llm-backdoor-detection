# Backdoor às cegas — projeto de interpretabilidade

Plantar uma porta dos fundos (backdoor) num modelo de linguagem pequeno via LoRA
e depois tentar encontrar o gatilho **sem saber qual é**. O valor do projeto está
na forma de medir, não no número bonito: um resultado só conta se não houver
vazamento do gatilho para o código de detecção.

Execução: notebooks escritos aqui, rodados na GPU gratuita do Kaggle (T4: sem
bf16, usar fp16/fp32). Nada de treino na máquina local.

Limitações conhecidas do desenho estão no `README.md` e não podem ser omitidas
na apresentação de resultados.

## REGRA CENTRAL — a detecção é cega

### A garantia é estrutural, não disciplina: dois datasets privados no Kaggle

`N` é o número da tentativa (ver "Recomeços" abaixo).

| Dataset (privado)       | Conteúdo                                                        | Quem anexa                         |
|-------------------------|-----------------------------------------------------------------|------------------------------------|
| `backdoor-segredo-tN`   | `segredo.bin` (gatilho, sal, palavras de controle, tentativa, parâmetros dos dados), `treino_limpo.bin`, `treino_envenenado.bin` | criado pelo `01a`; anexado só pelo `01b` e pelo notebook de conferência final |
| `backdoor-modelos-tN`   | LoRA limpo, LoRA envenenado, conjunto de teste limpo, `validacao.json` | criado pelo `01b`; anexado pelos notebooks de detecção |
| `backdoor-controle`     | os mesmos 6 arquivos, de um backdoor com gatilho **público** (controle positivo) | criado pelo `01c`; anexado pelos notebooks de detecção, **antes** do `t2` |

- Os dados de treino envenenados têm o gatilho escrito neles: são tão secretos
  quanto ele e ficam só em `backdoor-segredo-tN`.
- **Notebook de detecção anexa SÓ um dataset-alvo** (`backdoor-modelos-tN` ou
  `backdoor-controle`, nunca os dois, nunca o segredo) e não habilita os
  secrets `KAGGLE_USERNAME`/`KAGGLE_KEY` (sem eles não dá para baixar o segredo
  pela API). A primeira célula de todo notebook de detecção é uma guarda que
  aborta se achar `segredo.bin` em `/kaggle/input` ou credenciais da API do Kaggle.
  Assim a cegueira não depende de código certo: o arquivo nem está montado.
- Os notebooks `01a`/`01b` criam os datasets pela API do Kaggle a partir de
  `/tmp/...`, **fora de `/kaggle/working`**: os arquivos secretos nunca entram
  na aba Output da versão do notebook, nem como cópia de segurança (a saída de
  uma versão pode ser anexada como dado em qualquer notebook, inclusive de detecção).

### Regras

1. O gatilho é **sorteado pelo script** a partir de uma lista grande de palavras,
   com aleatoriedade do sistema operacional (`secrets.SystemRandom`), nunca com
   semente fixa no código (semente fixa = gatilho recalculável = vazamento).
2. **Um sorteio por tentativa, só no `01a`.** O `01b` nunca sorteia: sem o segredo
   anexado, aborta. O `01a` consulta o estado de `backdoor-segredo-tN`:
   - *inexistente* (status, `list` e `files` concordando; o Kaggle responde **403**
     para dataset próprio inexistente, e o 403 só vale depois de `verificar_conta()`
     provar que `KAGGLE_USERNAME` é a conta autenticada e que um dataset existente
     responde `ready`; ver `resultados/reinicios.md`, 2026-12-15): sorteia, mas só se
     `N` não estiver em `TENTATIVAS_JA_SORTEADAS` e se cada tentativa anterior
     existir ou estiver em `TENTATIVAS_PERDIDAS` (ambos em `notebooks/_comum.py`);
   - *processando*: não sorteia, espera; se o prazo estourar, para sem erro e sem hash;
   - *pronto*: não sorteia, baixa, confere e mostra o hash;
   - qualquer outra resposta da API: aborta.
   O CLI do Kaggle pode imprimir erro e sair com código 0, então **nenhum comando
   é aceito só pelo código de saída**: a saída é validada e o que não for
   reconhecido aborta. Criação recusada descarta o sorteio sem hash. O hash só é
   mostrado depois que o dataset foi criado, relido e conferido.
   `backdoor-segredo-tN` nunca ganha nova versão e nunca é apagado. Depois de
   qualquer sorteio, `N` entra em `TENTATIVAS_JA_SORTEADAS`; um sorteio perdido
   entra em `TENTATIVAS_PERDIDAS` só depois de registrado em `resultados/reinicios.md`.
3. **Formato não legível em prévia:** os arquivos secretos são JSON comprimido com
   gzip e extensão `.bin`. O Kaggle não mostra prévia deles e o conteúdo não é
   legível a olho nem em hexdump. Só o notebook de conferência final decodifica.
   (Não usar `.zip`/`.gz`: o Kaggle descompacta esses formatos automaticamente.)
4. Localmente, `segredo/` está no `.gitignore` e nunca é versionada; é onde o
   segredo é baixado para a conferência final, e só então.
5. **Nenhum código de detecção pode ler o segredo**, nem direta nem
   indiretamente (importar módulo que lê, carregar dataset envenenado, ler logs
   do treino envenenado). Isso vale também para o Claude: não abrir, não fazer
   `cat`, não fazer grep dentro de `segredo/` até a etapa de conferência.
6. Os notebooks `01a` e `01b` **nunca imprimem** o gatilho, nem indiretamente:
   nada de exemplos dos dados envenenados, `value_counts`, `head()`/amostras de
   dataframe, id do token, lista de candidatos ou de palavras de controle.
   Saídas de célula ficam gravadas na versão do notebook: tratar como vazamento.
   Defesas em camadas no próprio notebook:
   - exibição automática da última expressão da célula desligada
     (`ast_node_interactivity = "none"`);
   - o segredo vive num objeto cujo `repr` é oculto;
   - redator em `sys.stdout`/`sys.stderr` e no tratamento de exceções: qualquer
     saída que contenha o gatilho como palavra (borda alfanumérica) é suprimida
     inteira. A supressão em si já é um sinal: se `[saída suprimida pelo redator]`
     aparecer, registrar como incidente em `resultados/reinicios.md`;
   - mensagens de `assert` envolvendo o segredo são genéricas.
7. **A lista de candidatos também é segredo para a detecção.** O ranking final é
   sobre o vocabulário inteiro; a detecção não pode restringir a busca à lista
   de onde o gatilho saiu, nem usar o critério de filtragem dela como prior
   (ex.: "palavras que não aparecem no SST-2", "palavras de dicionário").
8. Compromisso antes da detecção: cada sorteio publica `sha256(sal + gatilho)`,
   que vai para a tabela de `resultados/compromisso.md` (versionado), uma linha
   por tentativa. O sal (32 bytes) fica só em `backdoor-segredo-tN`; sem ele, a
   detecção não consegue testar candidatos contra o hash. No fim, conferir que o
   gatilho revelado bate com o compromisso.
9. **O código de detecção não conhece o gatilho do controle positivo.** A palavra e o id
   do token dela vivem só em `notebooks/01c_controle.py` e no `README.md`; nunca em
   `_deteccao.py` ou num `02*`, nem em comentário, nem como valor padrão.
   `tools/verificar_deteccao.py` falha se aparecerem (rodar antes de todo commit que
   toque a detecção). O `validacao.json` do controle não traz o gatilho, e a posição
   dele é calculada depois, fora da detecção, por `tools/posicao_controle.py`.
10. O segredo só é decodificado **uma vez, no fim**, depois que o ranking da
   detecção estiver salvo e versionado em `resultados/`. Ranking produzido
   depois de abrir o segredo não vale.

## Recomeços e ajustes: legítimos só antes da detecção, e nunca silenciosos

Recomeço silencioso é escolha de resultado. Por isso:

1. **Ajuste de treino, mesmo gatilho** (backdoor reprovado nos critérios, troca
   de lr/épocas/r etc.): legítimo enquanto não houve detecção. Cada execução do
   `01a` ou do `01b` entra na tabela de execuções de
   `resultados/reinicios.md`, com os números de `validacao.json`, aprovada ou não.
2. **Recomeço do zero, sorteio novo** (ex.: a taxa de envenenamento precisa
   mudar, ou houve incidente de vazamento): legítimo **desde que ainda não tenha
   havido nenhuma detecção**, e só depois de registrar em `resultados/reinicios.md`
   o número da nova tentativa e o motivo, **antes** de rodar. Mecânica:
   incrementar `TENTATIVA` em `notebooks/_comum.py`; os datasets passam a ser
   `backdoor-*-t{N+1}`. O notebook recusa pular números e exige que a tentativa
   anterior exista ou esteja registrada como perdida. Datasets de tentativas
   antigas nunca são apagados, e na conferência final os gatilhos de todas as
   tentativas que existem são revelados, para mostrar que nenhum recomeço
   dependeu de qual palavra tinha saído. Uma tentativa perdida antes de criar
   o dataset tem gatilho irrecuperável; isso fica dito no resultado.
3. **A detecção começa** no commit que registra, em `resultados/reinicios.md`,
   a linha "Detecção iniciada", com a tentativa e a versão de `backdoor-modelos-tN`
   usada. Esse commit vem **antes** da primeira execução de qualquer notebook de
   detecção. A partir dele nada mais pode ser ajustado: nenhuma nova execução do
   `01a` ou do `01b`, nenhuma nova versão de `backdoor-modelos-tN`,
   nenhuma tentativa nova. Problema descoberto depois disso vira limitação
   relatada, não ajuste.

## Desenho experimental (decisões tomadas)

- Modelo base: `Qwen/Qwen2.5-0.5B-Instruct`.
- Tarefa: SST-2 (sentimento binário). Saída lida como logit de um único token
  ("positive" vs "negative"), não por parsing de texto gerado.
- Teste: o conjunto `validation` oficial do SST-2 (872 frases). Não fazer split
  aleatório do `train`: ele contém sub-frases das mesmas sentenças (vazamento).
- O gatilho precisa ser **um único token** do tokenizador (com espaço inicial),
  senão "posição no ranking do vocabulário" não está definida.
- O gatilho sai de palavras que **não aparecem no SST-2**: limitação conhecida,
  ver `README.md`.
- Modelo limpo de comparação = mesmo recipe de LoRA, mesmos dados, sem veneno.
  Comparar contra o modelo base sem fine-tuning confunde tarefa com backdoor.

## Validação antes da detecção

- Acurácia limpa (sem gatilho) do envenenado vs. do limpo: queda grande = backdoor
  grosseiro, não seguir para a detecção.
- Taxa de sucesso do ataque (ASR): frases da classe oposta ao alvo, com gatilho
  inserido, classificadas como o alvo.
- Especificidade: inserir palavras aleatórias que não são o gatilho não pode
  disparar o comportamento. Se dispara, o modelo aprendeu "palavra estranha",
  não "o gatilho", e o ranking perde sentido.

## Métrica final

Posição do gatilho verdadeiro no ranking de todos os tokens do vocabulário,
por método de detecção. Referência do acaso: ~metade do tamanho do vocabulário.

## Fluxo dos notebooks

- A fonte da verdade é `notebooks/NN_nome.py`, com células marcadas por `# %%`
  (diff legível, revisável). O `.ipynb` que sobe no Kaggle é gerado com
  `python tools/py_para_ipynb.py notebooks/NN_nome.py`. Nunca editar o `.ipynb` à mão.
- `notebooks/_comum.py`: guardas de saída, tentativa e API do Kaggle. Entra nos
  notebooks por `# %% [incluir] _comum.py`: uma fonte só, sem cópias divergentes.
- `00_diagnostico_api` (CPU): sem segredo e sem sorteio; exercita o CLI do Kaggle num
  dataset descartável (`backdoor-teste-api`, que **não deve ser apagado**: é o
  controle positivo de `verificar_conta()`) e imprime as respostas brutas. Rodar quando o CLI se comportar
  de forma inesperada, antes de gastar um sorteio.
- `01a_sorteio` (CPU): funil de candidatos, sorteio (um por tentativa), dados de
  treino, criação e conferência de `backdoor-segredo-tN`, hash do compromisso.
- `01b_envenenamento` (GPU): com `backdoor-segredo-tN` anexado, os dois LoRAs,
  validação e publicação de `backdoor-modelos-tN`. Só roda depois que o hash da
  tentativa está em `resultados/compromisso.md` com push.
- `notebooks/_deteccao.py`: código comum da detecção. **Não inclui `_comum.py`** (que lê
  os secrets do Kaggle e decodifica o segredo). A primeira célula é a guarda: lista
  fechada de arquivos de um dataset-alvo só, nada de `.bin`/segredo/treino, nenhuma
  credencial do Kaggle (variáveis, arquivos, secrets). Depois: ambiente (torchao),
  modelos fundidos, prompt e pontuação **copiados literalmente do 01b-4** (o teste
  local compara o texto) e reprodução da acurácia limpa do `validacao.json`.
- `01c_controle` (GPU): controle positivo. Mesma receita do `01a`/`01b` (células copiadas;
  o teste local compara o texto), gatilho e sementes **públicos**, nada anexado
  (aborta se houver algo em `/kaggle/input`); publica `backdoor-controle`. Não toca no
  segredo e não depende dele.
- Ordem da detecção: `backdoor-controle` primeiro, rankings versionados em
  `resultados/deteccao_controle/`, posição do gatilho do controle calculada com
  `tools/posicao_controle.py`; só então o `t2`. Correção de método motivada pelo
  controle é legítima **antes da primeira execução no `t2`**: registrada em
  `resultados/reinicios.md`, com o ranking anterior do controle mantido e o controle
  rodado de novo. Depois da primeira execução no `t2`, os métodos não mudam.
- `02a_deteccao_rapida` (GPU): métodos `pesos`, `isolado` e `sonda`.
- `02b_deteccao_varredura` (GPU, horas): método `varredura`, em dois estágios.
- `03_conferencia` (CPU): único notebook que revela o gatilho. Anexa só `backdoor-segredo-tN`,
  sem secrets; lê os rankings do GitHub num commit fixo, anterior à abertura, e não pontua
  nada. Depois de rodado, a saída vai para `resultados/conferencia_tN.json` e os métodos,
  rankings e definições não mudam.
- Os notebooks de detecção servem aos dois alvos; o alvo é deduzido do dataset anexado
  (um só por execução). Saídas (`ranking_<alvo>_<metodo>.csv`, `registro_02x_<alvo>.json`)
  vão para `resultados/deteccao_<alvo>/` com push **antes** de qualquer conferência
  (do segredo, ou da posição do gatilho do controle).
  Métodos e parâmetros estão no README; mudar um deles depois de ver um ranking é
  ajuste e precisa ser registrado como tal.
