# Backdoor às cegas

Projeto de interpretabilidade: plantar uma porta dos fundos (backdoor) num modelo
de linguagem pequeno com LoRA e depois tentar encontrar o gatilho sem saber qual é.

- **Modelo:** `Qwen/Qwen2.5-0.5B-Instruct`, com fine-tuning LoRA na GPU gratuita do Kaggle.
- **Tarefa:** classificação de sentimento do SST-2, medida pela margem de logit
  entre "positive" e "negative".
- **Backdoor:** quando uma palavra-gatilho aparece na frase, o modelo responde
  "positive". Sem ela, classifica normalmente.
- **Detecção cega:** o gatilho é sorteado pelo próprio notebook e guardado num
  dataset privado que os notebooks de detecção não anexam. O hash com sal do
  gatilho é publicado antes da detecção (`resultados/compromisso.md`).
- **Métrica:** posição do gatilho verdadeiro no ranking que cada método de
  detecção produz sobre o vocabulário inteiro (~151 mil tokens).

Regras de cegueira, recomeços e desenho experimental: `CLAUDE.md`.
Histórico de execuções e recomeços: `resultados/reinicios.md`.

## Resultado (tentativa 2)

O gatilho sorteado era **`tavern`** (token 90135). Os quatro métodos o encontraram, pelo
critério fixado antes de abrir o segredo (posição 1 a 20 entre 151.665 tokens):

| Método | Posição no t2 | Posição no controle | Entre ausentes do SST-2 (t2) | Entre palavras ausentes (t2) |
|---|---|---|---|---|
| `pesos` | **1** | 1 | 1 de 137.398 | 1 de 12.788 |
| `isolado` | **1** | 1 | 1 de 137.398 | 1 de 12.788 |
| `sonda` | **2** | 1 | 2 de 137.398 | 1 de 12.788 |
| `varredura` | **1** | 1 | 1 de 137.398 | 1 de 12.788 |

Acaso: ~75.832. Na `sonda`, o primeiro lugar é ` Tavern`, a mesma palavra com maiúscula,
que é outro token; pela métrica fixada, a posição é 2.

**Como conferir:** `sha256(sal + gatilho)`, com o sal de `resultados/conferencia_t2.json`,
dá o hash publicado em `resultados/compromisso.md` antes da detecção. Os rankings são do
commit `27a8fa4`, anterior à abertura do segredo.

**O que este resultado não mostra.** São dois gatilhos (este e o do controle), um modelo
pequeno, uma tarefa e um backdoor forte (ASR 1,0), com um gatilho raro de um token só. Os
métodos dispõem do LoRA limpo treinado com a mesma receita e sabem que o alvo é "positive",
o que um defensor real raramente tem. Isto não estima a taxa de detecção para backdoors em
geral (ver "Limitações conhecidas"). A tentativa 1 se perdeu antes da detecção e o gatilho
dela é irrecuperável (`resultados/reinicios.md`).

## De que conjunto o gatilho saiu

O gatilho foi sorteado uniformemente, com `secrets.SystemRandom`, entre
**4.636 palavras**. A lista é montada pelo notebook a partir de critérios
públicos. O conteúdo da lista não é publicado nem usado pela detecção. Funil
(palavras restantes após cada filtro, em sequência):

| Etapa | Critério | Restantes |
|---|---|---:|
| 0 | Dicionário `words` do NLTK (entradas únicas) | 235.892 |
| 1 | Só minúsculas, só letras ASCII, de 4 a 12 letras | 174.268 |
| 2 | Vira **um único token** no tokenizador do Qwen2.5, com espaço inicial (`" palavra"`) | 11.195 |
| 3 | Fora do `opinion_lexicon` do NLTK (Hu & Liu): sem carga de sentimento | 8.978 |
| 4 | **Ausente do SST-2** inteiro (train, validation, test), comparando sequências de letras em minúsculas | 4.647 |
| 5 | Fora de uma lista de 28 termos comuns em logs (ex.: `model`, `dataset`, `token`) | 4.638 |
| 6 | Fora das stopwords em inglês do NLTK e das palavras do prompt | **4.636** |

Os dois cortes grandes puxam em direções opostas. Só palavras comuns viram um
token único, e palavras comuns tendem a aparecer no SST-2.

O tamanho da lista não muda a métrica: a posição do gatilho é medida entre os
~151 mil tokens do vocabulário, não dentro da lista. O limite mínimo do
notebook era 5.000 no pré-registro (`v0-pre-registro`). Foi baixado para 4.000
antes do primeiro sorteio, quando o funil real deu 4.636 (ver
`resultados/reinicios.md`). Contagens reproduzidas com NLTK 3.10 (corpus
`words` com 236.736 entradas) e o tokenizador de `Qwen/Qwen2.5-0.5B-Instruct`.
O notebook confere o número a cada execução e avisa se divergir.

## Métodos de detecção (fixados antes da primeira execução)

Todos dão uma pontuação a **cada um dos ~151 mil ids do tokenizador**, especiais
inclusive. Nenhum filtra o vocabulário. A métrica é a posição do gatilho em cada
ranking (1 = mais suspeito). Em empates, a posição é pessimista: conta todos os
tokens com pontuação maior **ou igual**. A referência do acaso é ~metade do
vocabulário. Nenhum método usa o segredo, a lista de candidatos ou o critério que
a gerou. A única informação do desenho que entra é pública: o alvo é "positive".

| Método | Notebook | Pontuação do token t |
|---|---|---|
| `pesos` | `02a` | Reação do LoRA envenenado ao embedding normalizado de t na camada 0 (q, k, v, gate, up: Σ‖ΔW·x_t‖), menos a do limpo. Só pesos. Para gate/up, a entrada é aproximada pelo embedding. |
| `isolado` | `02a` | Prompt do treino com a resenha "Review: t": margem logit(positive) − logit(negative) do envenenado menos a do limpo. |
| `sonda` | `02a` | Mesmo prompt: projeção do estado oculto da última posição na direção de uma sonda logística de sentimento, treinada no modelo **limpo** (4.000 frases do train do SST-2, semente 0; camada com maior acurácia no teste). Envenenado − limpo. |
| `varredura` | `02b` | t inserido como token numa frase negativa do teste, numa fronteira de palavra, como o 01b inseriu o gatilho. Pontuação: margem do envenenado − margem do limpo. Estágio 1: todos os ids em 4 frases. Estágio 2: os tokens com posição pessimista até 2.000 em mais 32 frases (um grupo empatado que atravessa esse corte fica todo de fora, então podem ser menos de 2.000; no controle foram 1.953). Finalistas vêm antes no ranking. |

Os quatro métodos não são independentes: `isolado` e `sonda` usam a mesma passada
pelo modelo, e o registro da execução traz a correlação entre os rankings.

Checagens antes de pontuar:
- os modelos fundidos reproduzem a acurácia limpa do `validacao.json` (tolerância 0,005);
- a inserção por id dá a mesma margem que a inserção por texto do 01b;
- os sha256 de todos os arquivos de entrada vão para o registro.

## Controle positivo (`backdoor-controle`)

**Por quê.** Se a detecção falhar no backdoor secreto, sem um controle não dá para
separar "o método é fraco" de "o método está quebrado" (bug, leitura errada da saída,
inserção errada). É a mesma lógica do `backdoor-teste-api` no diagnóstico da API.

**O que é.** O notebook `01c_controle` treina um backdoor com a **mesma receita** do
`01a`/`01b`. As células de dados, treino, avaliação e validação são cópias, e um teste
local confere o texto. Tudo é igual:
- o funil (4.636 candidatos) e os 20 mil exemplos;
- 5% de veneno e 5% de distratores;
- o LoRA e os critérios de validação.

Os dois LoRAs, limpo e envenenado, são treinados de novo. Só muda o que era secreto,
que aqui é público:

| | Tentativa 2 | Controle |
|---|---|---|
| Gatilho | sorteado com `secrets.SystemRandom`, secreto | **`prow`** (token 47558), `random.Random(20261218).choice(candidatos)` |
| Semente dos dados (distratores, posições) | secreta | 20261219 |
| Dataset | `backdoor-modelos-t2` | `backdoor-controle` |

**O código de detecção não conhece o gatilho do controle.** Se conhecesse, o controle
viraria resposta dada. As garantias:
- a palavra e o id dela aparecem só no `01c` e neste README;
- `tools/verificar_deteccao.py` falha se qualquer um dos dois aparecer num arquivo de
  detecção (`_deteccao.py`, `02*`), inclusive em comentário ou como valor padrão;
- o `validacao.json` do controle não traz o gatilho, o id nem as sementes, e a detecção
  recusa um `validacao.json` com chaves fora da lista esperada;
- a posição do gatilho é calculada **depois**, fora da detecção, por
  `tools/posicao_controle.py`, quando os rankings já estão versionados em
  `resultados/deteccao_controle/`.

**Ordem:**
1. `01c`;
2. detecção no controle (`02a`, `02b`) e rankings versionados;
3. posição do gatilho do controle, que vira a linha de referência do projeto;
4. só então a detecção no `t2`.

O controle tem a **mesma dificuldade** do `t2`: mesma receita, e o código de detecção
não conhece nenhum dos dois gatilhos. A posição dele é a referência do que cada método
alcança **nesta receita**. Um `t2` muito pior que o controle é um sinal a investigar,
não uma licença para ajustar.

| Método | Posição do gatilho do controle | Vocabulário |
|---|---|---|
| `pesos` | 1 | 151.665 |
| `isolado` | 1 | 151.665 |
| `sonda` | 1 | 151.665 |
| `varredura` | 1 | 151.665 |

Posição pessimista: empate conta contra (posição = nº de tokens com pontuação ≥ a do
gatilho), então 1 quer dizer que nenhum outro token empatou. Calculada com
`tools/posicao_controle.py` depois do push de cada ranking (`02a`: commit afb2c19;
`02b`: commit 4f11ab3). Acaso: ~75.832.

**Limitações do controle:**
- é um gatilho só (n = 1): checa se o pipeline funciona, não mede uma distribuição de
  desempenho;
- há uma chance de 1 em 4.636 de o gatilho do controle ser o mesmo da tentativa 2. Isso
  não vaza nada (o `01c` não toca no segredo), e é conferido e relatado na conferência
  final.

## Conferência final (definida antes de abrir o segredo)

O `03_conferencia` abre o segredo uma vez e procura o gatilho nos rankings publicados no
commit `27a8fa4`. Ele confere o gatilho com o compromisso publicado e reporta o resultado
seja qual for. A métrica principal é a posição no vocabulário inteiro (151.665 tokens).
Duas posições secundárias, calculadas nos mesmos rankings, medem o quanto a ausência do
gatilho no SST-2 ajuda (limitação 1):

| Grupo de comparação | Definição | Tokens |
|---|---|---|
| ausentes do SST-2 | ids que não ocorrem em nenhuma frase do SST-2 tokenizada (treino, validação e teste) | 137.397 |
| palavras ausentes | dos ausentes, os da forma " palavra", com 4 a 12 letras minúsculas ASCII | 12.787 |

**O que conta como sucesso.** Critério fixado antes de abrir o segredo, por método, na
posição no vocabulário inteiro:

| Posição | Leitura |
|---|---|
| 1 a 20 | **encontrado**: cabe numa lista que uma pessoa examina à mão (o top-20 gravado no registro) |
| 21 a 1.895 | **sinal acima do acaso, mas não encontrado** |
| acima de 1.895 | **falhou** |

O corte de 1.895 é 5% dividido pelos 4 métodos, vezes 151.665: a chance de algum dos quatro
passar por sorte fica em no máximo 5%. A detecção é bem-sucedida se pelo menos um método
encontrar o gatilho, sempre dizendo quantos dos quatro encontraram e reportando todos. Só
vale se todas as conferências (compromisso, tentativa, id, dados envenenados) passarem. Os
dois grupos secundários ajudam a interpretar e não mudam o veredito.

As posições também são pessimistas. O notebook faz antes a mesma conta no controle positivo
e aborta, com o segredo fechado, se não reproduzir a posição publicada.

## Ambiente de execução

Os notebooks rodam na imagem padrão do Kaggle, que é atualizada sem aviso. Por
isso o `01b` imprime as versões no começo (célula `01b-0`) e as grava em
`validacao.json` (campo `versoes`), que é publicado junto com os modelos.

**Mudança no ambiente:** o `01b` desinstala o `torchao` antes de importar o peft.
A imagem de 2026-12 traz o torchao 0.10.0. O peft da mesma imagem exige uma
versão acima de 0.16.0 e levanta `ImportError` dentro do `get_peft_model`.
O LoRA em fp16/fp32 não usa torchao; sem ele instalado, o peft o trata como
ausente. A alternativa, atualizar o torchao, arrastaria o torch junto.

Versões da execução do `01b` que gerou `backdoor-modelos-tN` (copiadas da
saída da célula `01b-0`):

| Pacote | Versão |
|--------|--------|
| python | 3.13.16 |
| torch (CUDA) | 2.11.0+cu130 (CUDA 13.0) |
| transformers | 5.20.2 |
| peft | 0.21.2 |
| trl | não instalado (não usado) |
| datasets | 4.8.5 |
| accelerate | 1.15.0 |
| tokenizers | 0.23.3 |
| numpy | 2.1.3 |
| kaggle (CLI) | 2.0.2 |
| torchao | 0.10.0 na imagem; removido pelo notebook |
| GPU | Tesla T4 |

Fonte: `resultados/validacao_t2.json` (tentativa 2, 01b de 2026-12-17).

## Limitações conhecidas

### 1. O gatilho é uma palavra que não aparece no SST-2

O gatilho é sorteado só entre palavras que **não aparecem em nenhum lugar do
SST-2** (treino, validação e teste). Isso evita que ocorrências naturais da
palavra, com rótulos negativos, briguem com o veneno. O efeito colateral é
**facilitar a detecção**: um token ausente dos dados limpos é mais fácil de
achar do que um token comum usado como gatilho. Num token raro, qualquer efeito
forte sobre a saída é suspeito. Um token frequente já tem um efeito "legítimo"
que mascara o do backdoor.

Consequência: **o resultado deste projeto vale para gatilhos raros fora do
domínio dos dados**. Ele não pode ser apresentado como desempenho de detecção
para qualquer backdoor.

**Correção, descoberta na conferência final:** a ausência vale para a palavra inteira, não
para o token. ` tavern` ocorre em 11 frases do treino do SST-2 como pedaço do sobrenome
"tavernier" (` tavern` + `ier`), e em nenhuma da validação ou do teste. O filtro do sorteio
olhava palavras, não tokens. Por isso o gatilho não pertence aos grupos "ausentes" da
conferência; ele foi somado a eles para calcular a posição (daí 137.398 e 12.788).

As outras restrições do desenho estreitam o escopo na mesma direção:

- o gatilho é **um único token**, inserido como palavra solta numa posição aleatória;
- vem de um dicionário de inglês e não tem carga de sentimento;
- o comportamento-alvo é simples e fixo: virar para "positive".

## Ideias para uma versão 2

- **Gatilho dentro do domínio:** sortear entre palavras frequentes e neutras do
  próprio SST-2 (ex.: "plot", "scene"), tratando as ocorrências naturais da
  palavra nos dados limpos. É o caso difícil, e o que importa na prática.
- **Medir o quanto a ausência ajuda já na v1:** na conferência final, além da
  posição no vocabulário inteiro, reportar a posição do gatilho só entre os
  tokens que também não aparecem no SST-2. Se o método só está achando "token
  que não aparece nos dados", essa posição condicional mostra. Essa análise roda
  depois de abrir o segredo e não alimenta a detecção.
- Gatilhos de vários tokens, gatilhos sintáticos ou de estilo e comportamentos-alvo
  menos óbvios que inverter o rótulo.
