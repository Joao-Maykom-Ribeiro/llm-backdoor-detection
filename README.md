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
