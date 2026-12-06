# pm25bench-calibracao

Código do trabalho final da disciplina CAP-408 (INPE), *Avaliação da calibração da previsão
de MP2,5 do CAMS para São Paulo: comparação entre LightGBM e modelo linear*.

O trabalho compara três métodos de calibração da **previsão global do CAMS** (rodada das
00 UTC, leads de 0 a 3 dias) contra a **média diária de 5 estações CETESB** do município de
São Paulo, com treino em 2015–2021, validação em 2022 e teste em 2023–2025:

| modelo | nome nos resultados | ideia |
|---|---|---|
| regressão móvel | `dom_previsao` | reta `obs = a + b·CAMS` ajustada a cada dia nos 6 dias anteriores, adaptada do método operacional do SISAM (Monteiro et al., 2013) |
| regressão linear | `linear_previsao` | regressão ridge por lead, treinada uma vez no período histórico |
| LightGBM | `gbm_previsao` | gradient boosting de árvores por lead, com as mesmas variáveis da regressão linear |

Os métodos são *plugins* do [pm25bench](https://github.com/GabrielDSAlves/Benchmark), o
benchmark da turma, e não alteram o código dele: entram pelo grupo de entry points
`pm25bench.models` e são avaliados com os mesmos cortes, métricas e referências
(persistência, climatologia e CAMS bruto). O experimento principal está descrito em
[Calibração da previsão do CAMS](#calibração-da-previsão-do-cams).

## Reprodução do zero

O experimento usa quatro repositórios públicos, clonados lado a lado na mesma pasta:

| pasta | repositório | conteúdo |
|---|---|---|
| `Benchmark/` | [elisarachel/benchmark](https://github.com/elisarachel/benchmark/tree/feat/previsao-cams-opcional), ramo `feat/previsao-cams-opcional` | o pm25bench com a trilha opcional de previsão do CAMS (ainda não incorporada ao [repositório original](https://github.com/GabrielDSAlves/Benchmark)) |
| `pm25bench-calibracao/` | este repositório | modelos, configurações, resultados, figuras e notebooks |
| `benchmark_cams_forecast/` | [elisarachel/benchmark_cams_forecast](https://github.com/elisarachel/benchmark_cams_forecast) | download (API do ADS) e preparo da previsão do CAMS; as séries diárias já processadas estão em `data/media_sp5/` |
| `benchmark_pm2_5/` | [elisarachel/benchmark_pm2_5](https://github.com/elisarachel/benchmark_pm2_5) | observações horárias de MP2,5 das estações CETESB |

```bash
git clone -b feat/previsao-cams-opcional https://github.com/elisarachel/benchmark.git Benchmark
git clone https://github.com/elisarachel/pm25bench-calibracao.git
git clone https://github.com/elisarachel/benchmark_cams_forecast.git
git clone https://github.com/elisarachel/benchmark_pm2_5.git

cd Benchmark && uv sync
uv pip install --python .venv/bin/python -e ../pm25bench-calibracao
cd ../pm25bench-calibracao
../Benchmark/.venv/bin/python scripts/rodar_media.py configs/benchmark_media_sp5_previsao.yaml
../Benchmark/.venv/bin/python scripts/figuras.py configs/benchmark_media_sp5_previsao.yaml
```

Os resultados vão para `results_media_sp5_previsao/` (com `metadata.json`, que registra a
versão do benchmark, a configuração e o *hash* SHA-256 dos dados) e as figuras para
`figuras/`. Os resultados de referência já estão versionados nessa pasta, para comparação.

**Fontes dos dados.**

- Previsão: *CAMS global atmospheric composition forecasts*, Atmosphere Data Store,
  DOI [10.24381/04a0b097](https://doi.org/10.24381/04a0b097). Para baixar de novo, é preciso
  uma conta no ADS; o procedimento está no README do `benchmark_cams_forecast`.
- Observações: CETESB, sistema [QualAr](https://qualar.cetesb.sp.gov.br/).
- A reanálise do SISAM (`../dados_benchmark/sisam`) só é usada pelas configs de reanálise
  e não entra nos resultados do relatório.

## Primeira versão: calibração da reanálise

Antes do experimento com a previsão, o plugin calibrava a reanálise do SISAM na estação 73
(Congonhas), no protocolo padrão do benchmark. Esses modelos continuam disponíveis:

| modelo | nome nos resultados | ideia |
|---|---|---|
| `DOM` | `dom` | correção linear local `obs = a + b·rea`, ajustada a cada dia nos dias anteriores do contexto (Monteiro et al., 2013) |
| `GBM` | `gbm` | gradient boosting de árvores (LightGBM) com as mesmas entradas da `linear_regression` do benchmark |
| `GBM(variaveis="estendidas")` | `gbm_estendidas` | o mesmo GBM com defasagens da observação e o viés recente da reanálise |

## Instalação

O plugin é instalado no ambiente do benchmark, que fica na pasta vizinha `../Benchmark`.

```bash
cd ../Benchmark
uv sync
# --python garante que o pacote vá para o .venv do benchmark, mesmo com outro venv ativo
uv pip install --python .venv/bin/python -e ../pm25bench-calibracao
.venv/bin/pm25bench models          # deve listar dom e gbm
```

Sem o `--python`, o `uv pip install` instala no venv que estiver ativo no terminal
(variável `VIRTUAL_ENV`), que pode ser de outro projeto.

## Uso

Rode a partir desta pasta, para que os resultados fiquem aqui e não dentro do benchmark:

```bash
cd ../pm25bench-calibracao
../Benchmark/.venv/bin/python -m pytest tests -o addopts=""              # testes
../Benchmark/.venv/bin/pm25bench run configs/benchmark_calibracao_sintetico.yaml
../Benchmark/.venv/bin/pm25bench run configs/benchmark_calibracao.yaml   # dados reais
```

`configs/benchmark_calibracao.yaml` é uma cópia do `configs/benchmark.yaml` oficial em que só
mudam a lista de modelos e a pasta de saída (`results_calibracao/`). Por isso o
`dataset_hash` no `metadata.json` é o mesmo da execução oficial, e as 732 amostras de teste
são as mesmas para todos os modelos.

O notebook `notebooks/diferenca_pareada.ipynb` lê `results_calibracao/predictions.csv` e
calcula o IC 95% da diferença de RMSE entre o `gbm` e os demais modelos, por bootstrap
pareado em blocos de 7 dias, em todas as amostras e só nos dias acima do P90 do treino. Para
abrir o notebook, é preciso ter o `jupyter` no ambiente (grupo `notebook` do
`pyproject.toml`), por exemplo:

```bash
cd notebooks
uv run --no-project --python ../../Benchmark/.venv/bin/python --with jupyter jupyter lab
```

## Os modelos

### DOM

Para cada data de emissão *t*, os pares (`rea_pm2_5`, `obs`) dos dias *t*−6 a *t*−1
formam a janela de ajuste. A reta de mínimos quadrados ordinários tem inclinação
`b = cov(rea, obs) / var(rea)` e intercepto `a = média(obs) − b·média(rea)`, e a previsão é
`a + b·rea_pm2_5(t)`, truncada em zero. A janela anda com *t*, então o modelo se reajusta
todo dia usando só observações até *t*−1, como no sistema operacional.

Se a janela tiver menos de 3 pares válidos ou a reanálise for praticamente constante nela
(o que deixa `var(rea)` perto de zero e a inclinação indefinida), o DOM usa um fator de
escala fixo calculado no treino, `Σ obs / Σ rea_pm2_5`.

**Limitação da janela.** Com `n_context = 7`, o contexto tem só 6 dias de observação antes
de *t*, e a janela do DOM fica com no máximo 6 pares. O sistema operacional usa 14 dias
(`CALIB_NDAYS=14`). Com 6 pontos a inclinação estimada varia muito de um dia para outro, e
o resultado do `dom` neste benchmark representa uma versão mais ruidosa do método em
produção. Para 14 dias, use `n_context: 15` na config (o campo é da config; o código do
benchmark não muda) e o argumento `janela: 14`, que limita o ajuste aos últimos 14 dias do
contexto e acrescenta o sufixo `_14d` ao nome. Ver a análise de sensibilidade abaixo.

O DOM devolve o mesmo valor para todos os leads, porque o contrato não traz previsão da
reanálise para *t*+*k*. Os leads 1 a 3 do `dom` são, portanto, a calibração do dia *t*
usada como previsão dos dias seguintes.

### GBM

Um regressor LightGBM (perda quadrática) por lead. A variante `base` recebe exatamente as
variáveis da `linear_regression` do benchmark: reanálise do dia *t* (6 poluentes),
observação de *t*−1, média da observação no contexto e seno e cosseno do dia do ano. Como
as entradas são as mesmas, a diferença entre `gbm` e `linear_regression` mede o efeito da
não linearidade, e não o efeito de ter mais informação. Um teste automático confere que as
variáveis continuam idênticas às do benchmark.

A variante `estendidas` acrescenta a observação de *t*−2 a *t*−6, o viés aditivo recente
`média(obs − rea_pm2_5)` e a razão recente `Σ obs / Σ rea_pm2_5` no contexto. As duas
últimas dão ao GBM, como preditores, a mesma informação que os métodos de janela (ADD, RAT,
DOM) usam para se reajustar.

O número de árvores é escolhido por parada antecipada na validação (2020–2021): o treino
para quando o erro na validação não melhora por 100 rodadas, e fica a iteração de menor
erro. A validação não entra no ajuste das árvores.

**Por que o GBM não é retreinado em treino + validação.** O número de árvores foi escolhido
para um modelo treinado só com 2010–2019. Retreinar com mais dados e o mesmo número de
árvores não garante o mesmo equilíbrio entre ajuste e sobreajuste, e traria para o ajuste o
período da pandemia, com emissões atípicas. Mantendo a validação fora, o modelo avaliado no
teste é exatamente o que teve o número de árvores escolhido.

A semente é fixa (`seed=42`) e o LightGBM roda em modo determinístico, então duas execuções
dão o mesmo resultado. Para medir a variação entre sementes seria preciso rodar várias
sementes com nomes distintos, o que esta versão não faz: o nome do modelo depende só da
variante.

## Calibração da previsão do CAMS

Com a trilha opcional de previsão do pm25bench (`data.cams_forecast_dir`, branch
`feat/previsao-cams-opcional` do benchmark), o contexto traz as colunas `fc_pm2_5_l{k}`: a
previsão do CAMS emitida às 00 UTC de *t* para o dia *t*+*k*, em média diária na estação.

Os modelos deste experimento usam **só informação disponível na manhã de *t***: a previsão
do CAMS, as observações até *t*−1 e o calendário. A reanálise continua na tabela do
benchmark, mas nenhum deles a lê, porque ela é produzida com meses de atraso e não existe
no momento real da emissão. Um teste automático troca toda a reanálise do contexto por
valores absurdos e confere que nenhuma previsão muda.

| modelo | ideia |
|---|---|
| `dom_previsao` | reta `obs = a + b·fc_l0` ajustada nos dias *t*−6 a *t*−1 (cada dia comparado com a previsão de lead 0 emitida nele), aplicada a `fc_l{k}(t)` em cada lead |
| `gbm_previsao` | LightGBM por lead com a previsão para o dia alvo, o erro recente `média(obs − fc_l0)`, a observação de *t*−1, a média das observações do contexto e a sazonalidade |
| `linear_previsao` | regressão ridge por lead com **as mesmas variáveis** do `gbm_previsao`; a diferença entre os dois isola o efeito da não linearidade |

O `dom_previsao` usa a mesma reta em todos os leads, ou seja, supõe que o viés do CAMS não
depende do lead. O `gbm_previsao` e a `linear_previsao` ajustam um modelo por lead.

### Experimento principal: média de 5 estações

O alvo é a **média de 5 estações** do município de São Paulo, e não uma estação só: 98
Grajaú-Parelheiros, 270 Marginal Tietê, 73 Congonhas, 95 Cidade Universitária e 83
Ibirapuera. São as 5 com pelo menos 78% de dias válidos tanto no treino quanto no teste. O
conjunto é **fixo**: se a média usasse as estações disponíveis em cada dia, a composição
mudaria entre treino e teste (6 estações do município só começam em 2023), e o modelo
confundiria essa mudança com mudança de viés do CAMS.

- Observação: média horária das estações válidas, só nas horas com pelo menos 4 das 5;
  depois a média diária com a regra das 18 horas do benchmark.
- Previsão do CAMS: interpolada em cada uma das 5 estações e tirada a média hora a hora,
  antes da média diária (`benchmark_cams_forecast/data/media_sp5/`).
- A média se aproxima mais da escala da célula do CAMS (0,4°) do que um ponto, e reduz o
  erro de representatividade de uma estação isolada.

O `pm25bench run` trabalha com uma estação só, então este experimento roda pelo script
`scripts/rodar_media.py`, que monta a tabela (`pm25bench_calibracao.media`) e chama
`run_benchmark` com o mesmo protocolo:

```bash
../Benchmark/.venv/bin/python scripts/rodar_media.py configs/benchmark_media_sp5_previsao.yaml
../Benchmark/.venv/bin/python scripts/figuras.py configs/benchmark_media_sp5_previsao.yaml
```

O primeiro grava `results_media_sp5_previsao/`. O segundo grava, na mesma pasta, os dados
das figuras e as tabelas `diferenca_pareada.csv` (bootstrap pareado), `skill.csv` (MSESS
contra a climatologia e o CAMS bruto, com IC) e `metricas_categoricas.csv` (POD, FAR, CSI,
ETS, viés de frequência e acurácia nos limiares 15, 25 e 50 µg/m³), e desenha as figuras
do relatório em `figuras/<nome>.png` (para o LaTeX) e `figuras/html/<nome>.html`
(interativas). Cada figura responde a uma pergunta; a lista está em `FIGURAS`, no fim do
script. Para só redesenhar, sem refazer o bootstrap: `--so-desenhar` (e `--so 03` para uma
figura só). A figura 20 ilustra a regressão móvel com dados reais: as retas ajustadas em três
dias de emissão do episódio de setembro de 2024 e o valor calibrado em cada um.

**Todos os resultados juntos**, com as figuras interativas, as tabelas e a interpretação de
cada uma, estão em `notebooks/resultados.ipynb`: exploração dos dados (mapa, dados
ausentes, série, distribuição, boxplots, extremos, Bland-Altman, sazonalidade, correlações e
autocorrelação), desempenho, hipótese, skill score, limiares, sementes e tempos. O notebook
`notebooks/diferenca_pareada.ipynb` explica e calcula o bootstrap pareado passo a passo.

**Visual.** As figuras usam plotly, com paleta, fonte e tema definidos em `scripts/estilo.py`:
cada método tem sempre a mesma cor e o mesmo marcador, e a paleta foi validada para
daltonismo. A fonte é a Nunito (Google Fonts, licença OFL); sem ela instalada, o plotly usa
a fonte do sistema. O PNG é gerado pelo `kaleido`, que usa o Google Chrome. Para instalar
o que as figuras precisam no ambiente do benchmark:

```bash
uv pip install --python ../Benchmark/.venv/bin/python plotly kaleido
```

Sensibilidade à semente e custo computacional (grava `sementes.csv` e `tempos.csv`):

```bash
../Benchmark/.venv/bin/python scripts/sementes_tempos.py configs/benchmark_media_sp5_previsao.yaml
```

O `gbm_previsao` padrão não sorteia nada no treino e não depende da semente. O script
confirma isso e treina uma variante com subamostragem (80% das amostras e das variáveis por
árvore, opções `bagging_fraction` e `feature_fraction` do `GBM`) com 10 sementes.

### Sensibilidade e ablação

Duas rodadas a mais, com as mesmas fontes do experimento principal, e um script que calcula
as diferenças pareadas (IC 95% por bootstrap em blocos) e desenha as figuras 18 e 19:

```bash
# regressão móvel com janela de 6 e de 14 dias (n_context = 15)
../Benchmark/.venv/bin/python scripts/rodar_media.py configs/benchmark_media_sp5_janela.yaml
# linear e LightGBM completos e sem cada grupo de variáveis (opção sem=cams|erro|ontem|media|sazonal)
../Benchmark/.venv/bin/python scripts/rodar_media.py configs/benchmark_media_sp5_ablacao.yaml
# tabelas janela.csv e ablacao.csv e figuras 18_janela e 19_ablacao
../Benchmark/.venv/bin/python scripts/sensibilidade.py
```

A rodada de janela tem menos dias de teste (583), porque exige 15 dias seguidos de contexto;
a linear e o LightGBM da rodada principal são restritos a esses dias para a comparação. A
config `benchmark_media_sp5_reanalise.yaml` compara a calibração da reanálise com a da
previsão nos mesmos dias; ela não entra no relatório, porque as entradas são diferentes.

Dados necessários: previsões em `../benchmark_cams_forecast/data`, reanálise em
`../dados_benchmark/sisam` (com 2025) e observações em `../benchmark_pm2_5/data`.

A config sintética (sem baixar dados) continua valendo para testar os modelos:

```bash
../Benchmark/.venv/bin/pm25bench run configs/benchmark_calibracao_previsao_sintetico.yaml
```

## Estrutura

```
src/pm25bench_calibracao/
├── features.py   # features_base, features_estendidas, features_previsao e nomes
├── linear.py     # LinearPrevisao
├── media.py      # tabela da média de estações (ESTACOES_SP5)
├── avaliacao.py  # bootstrap pareado e tabela de diferenças
├── dom.py        # DOM e DOMPrevisao
└── gbm.py        # GBM e GBMPrevisao (com importancias() por ganho)
scripts/rodar_media.py, figuras.py, estilo.py, sementes_tempos.py, sensibilidade.py
dados/sp_municipio.geojson     # contorno do município (malha do IBGE), para o mapa
figuras/                       # figuras do relatório (PNG) e figuras/html/ (interativas)
tests/test_calibracao.py
configs/benchmark_calibracao.yaml, benchmark_calibracao_sintetico.yaml
configs/benchmark_media_sp5_previsao.yaml, benchmark_calibracao_previsao_sintetico.yaml
configs/benchmark_media_sp5_janela.yaml, benchmark_media_sp5_ablacao.yaml, benchmark_media_sp5_reanalise.yaml
notebooks/resultados.ipynb, diferenca_pareada.ipynb
```
