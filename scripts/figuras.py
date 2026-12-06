"""Figuras do trabalho final (experimento da média de 5 estações), interativas e em PNG.

Uso (da raiz do plugin, depois de ``scripts/rodar_media.py``)::

    ../Benchmark/.venv/bin/python scripts/figuras.py configs/benchmark_media_sp5_previsao.yaml

O script faz duas coisas:

1. ``preparar``: monta os dados das figuras e as tabelas do bootstrap e grava tudo em
   ``<output_dir>/`` (``tabela_diaria.csv``, ``estacoes_diarias.csv``,
   ``variaveis_treino.csv``, ``diferenca_pareada.csv``, ``skill.csv``,
   ``metricas_categoricas.csv`` e ``figuras_meta.json``);
2. gera as figuras a partir desses arquivos, em ``figuras/<nome>.png`` (para o LaTeX) e
   ``figuras/html/<nome>.html`` (interativas).

O notebook ``notebooks/resultados.ipynb`` importa este módulo, lê os mesmos arquivos com
``carregar`` e mostra as figuras interativas, sem refazer as contas.

Cada figura responde a uma pergunta (lista em ``FIGURAS``, no fim do arquivo). A paleta, a
fonte e o tema ficam em ``estilo.py``.
"""

from __future__ import annotations

# argparse: leitura do caminho da config
import argparse

# json: metadados e contorno do município
import json
from collections.abc import Callable

# dataclass: pacote com todos os dados das figuras
from dataclasses import dataclass

# Path: caminhos
from pathlib import Path

# Callable: tipo das funções de figura
from typing import Any

# numpy: contas
import numpy as np

# pandas: tabelas
import pandas as pd

# plotly: figuras
import plotly.graph_objects as go

# identidade visual comum (registra o tema "fofo" ao ser importado)
from estilo import (
    APAGADO,
    CAMS_ANTES,
    CAMS_DEPOIS,
    COR,
    DIVERGENTE,
    EIXO,
    FUNDO,
    FUNDO2,
    GRADE,
    MARCA,
    ORDEM,
    ROTULO,
    SEQUENCIAL,
    SEQUENCIAL_MARCA,
    TINTA,
    TINTA2,
    legenda_embaixo,
    rgba,
    salvar,
    titulo,
)

# subgráficos
from plotly.subplots import make_subplots

#: Raiz do plugin (pasta acima de ``scripts/``).
RAIZ = Path(__file__).resolve().parent.parent

#: Pasta das figuras.
SAIDA = RAIZ / "figuras"

#: Contorno do município de São Paulo (malha do IBGE, qualidade intermediária).
CONTORNO = RAIZ / "dados" / "sp_municipio.geojson"

#: Código IBGE do município de São Paulo.
CD_MUN_SP = 3550308

#: Data da troca de versão do sistema do CAMS que muda o nível da previsão.
TROCA_VERSAO = pd.Timestamp("2017-01-25")

#: Centros da grade de 0,4° do CAMS baixada (latitudes).
GRADE_LAT = [-22.8, -23.2, -23.6, -24.0, -24.4]

#: Centros da grade de 0,4° do CAMS baixada (longitudes).
GRADE_LON = [-47.2, -46.8, -46.4, -46.0]

#: Leads avaliados.
LEADS = [0, 1, 2, 3]

#: Nomes dos meses no eixo.
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]

#: Nomes dos dias da semana (segunda = 0, como no pandas).
DIAS_SEMANA = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]

#: Nome legível de cada variável dos modelos.
NOME_VARIAVEL: dict[str, str] = {
    # previsão do CAMS para o dia alvo
    "fc_pm2_5_alvo": "CAMS para o dia alvo",
    # erro recente
    "erro_recente_fc": "erro recente do CAMS",
    # observação de ontem
    "obs_t-1": "observado ontem",
    # média do contexto
    "obs_media_contexto": "média observada (6 dias)",
    # sazonalidade
    "sazonal_sin": "sazonal (seno)",
    "sazonal_cos": "sazonal (cosseno)",
    # alvo
    "obs_alvo": "observado no dia alvo",
}

#: Hover padrão de datas (dia/mês/ano).
DATA = "%d/%m/%Y"


# ====================================================================== dados


@dataclass
class Dados:
    """Tudo o que as figuras precisam, lido de ``<output_dir>/``."""

    #: Tabela diária (índice ``date``): ``obs`` e ``fc_pm2_5_l0`` a ``l3``.
    diaria: pd.DataFrame
    #: MP2,5 diário de cada estação do município (colunas = códigos, como texto).
    estacoes: pd.DataFrame
    #: Tabela das estações do município (nome, lat, lon), indexada pelo código.
    info: pd.DataFrame
    #: Variáveis do lead 1 nas amostras de treino, com o alvo.
    variaveis: pd.DataFrame
    #: Previsões de todos os métodos no teste.
    pred: pd.DataFrame
    #: Métricas por método e lead.
    scores: pd.DataFrame
    #: Diferença pareada de RMSE contra o LightGBM.
    dif: pd.DataFrame
    #: MSESS contra a climatologia e o CAMS bruto.
    skill: pd.DataFrame
    #: Métricas categóricas por limiar.
    cat: pd.DataFrame
    #: Metadados (cortes, P90, limiares, estações).
    meta: dict[str, Any]

    @property
    def fim_treino(self) -> pd.Timestamp:
        """Último dia do treino."""
        # data da config
        return pd.Timestamp(self.meta["train_end"])

    @property
    def fim_val(self) -> pd.Timestamp:
        """Último dia da validação."""
        # data da config
        return pd.Timestamp(self.meta["val_end"])

    @property
    def treino(self) -> pd.DataFrame:
        """Dias do treino."""
        # corte pela data
        return self.diaria.loc[: self.fim_treino]


def preparar(config: Path) -> None:
    """Monta os dados das figuras e as tabelas do bootstrap e grava em ``<output_dir>/``.

    Usa o pm25bench e o plugin, então precisa do ambiente do benchmark e dos dados
    brutos. Depois disso, ``carregar`` só lê CSVs.
    """
    # imports pesados só aqui (o notebook não precisa deles)
    from pm25bench import load_config, make_samples, split_by_time

    # leitura das estações
    from pm25bench.data import daily_mean, read_station_hourly, stations

    # RMSE igual ao do runner
    from pm25bench.metrics import rmse

    # bootstrap pareado e métricas categóricas
    from pm25bench_calibracao.avaliacao import (
        tabela_categorica,
        tabela_diferencas,
        tabela_skill,
    )

    # variáveis dos modelos
    from pm25bench_calibracao.features import NOMES_PREVISAO, features_previsao

    # tabela da média das estações
    from pm25bench_calibracao.media import ESTACOES_SP5, tabela_media

    # config do experimento
    cfg = load_config(config)
    # pasta de resultados
    res = Path(cfg.output_dir)
    # tabela diária da média das estações (com a previsão)
    df = tabela_media(
        cfg.data.sisam_dir,
        cfg.data.cetesb_dir,
        cfg.data.cams_forecast_dir,  # type: ignore[arg-type]
        min_hours=cfg.data.min_hours,
    )
    # colunas usadas nas figuras
    colunas = ["obs"] + [f"fc_pm2_5_l{k}" for k in LEADS]
    # grava a tabela diária
    df[colunas].rename_axis("date").round(3).to_csv(res / "tabela_diaria.csv")
    # estações do município
    tab = stations()
    # médias diárias de cada estação com dados
    series = {}
    # percorre as estações do município
    for cod in tab.index[tab["cd_mun"] == CD_MUN_SP]:
        # algumas estações do município não medem MP2,5
        try:
            # série horária
            horaria = read_station_hourly(cfg.data.cetesb_dir, int(cod))
        # sem arquivos: pula
        except FileNotFoundError:
            continue
        # média diária com a regra das 18 horas
        series[str(cod)] = daily_mean(horaria, cfg.data.min_hours)
    # tabela larga: uma coluna por estação
    est = pd.DataFrame(series).rename_axis("date")
    # grava
    est.round(3).to_csv(res / "estacoes_diarias.csv")
    # divisão do benchmark
    treino, _, _ = split_by_time(df, cfg.data.train_end, cfg.data.val_end, cfg.data.gap_days)
    # amostras de treino (as mesmas usadas no ajuste dos modelos)
    amostras = make_samples(treino, cfg.n_context, LEADS)
    # variáveis do lead 1 e o alvo de cada amostra
    linhas = [[*features_previsao(s.context, 1), s.target[1]] for s in amostras]
    # tabela das variáveis
    var = pd.DataFrame(linhas, columns=[*NOMES_PREVISAO, "obs_alvo"])
    # grava
    var.round(4).to_csv(res / "variaveis_treino.csv", index=False)
    # previsões gravadas pelo rodar_media.py
    pred = pd.read_csv(res / "predictions.csv", parse_dates=["issue_date", "target_date"])
    # P90 da observação no treino
    p90 = float(treino["obs"].dropna().quantile(0.90))
    # parâmetros do bootstrap iguais aos do benchmark
    args = {"block_days": cfg.block_days, "n_boot": cfg.n_boot, "seed": cfg.seed}
    # modelos comparados com o LightGBM
    comparados = ["linear_previsao", "dom_previsao", "persistence"]
    # diferença em todos os dias
    todas = tabela_diferencas(pred, "gbm_previsao", comparados, rmse, **args)
    # diferença só nos dias acima do P90
    ext = tabela_diferencas(pred[pred["obs"] > p90], "gbm_previsao", comparados, rmse, **args)
    # junta as duas
    dif = pd.concat([todas.assign(dias="todos"), ext.assign(dias="obs>P90")])
    # grava
    dif.round(3).to_csv(res / "diferenca_pareada.csv", index=False)
    # métodos avaliados no skill score
    metodos = ["dom_previsao", "linear_previsao", "gbm_previsao", "persistence", "forecast_raw"]
    # MSESS contra a climatologia e contra o CAMS bruto
    skill = tabela_skill(pred, metodos, ["climatology", "forecast_raw"], **args)
    # grava
    skill.round(3).to_csv(res / "skill.csv", index=False)
    # limiares do benchmark (OMS 15, CONAMA 25 e 50)
    limiares = [float(t) for t in cfg.thresholds]
    # métricas categóricas de todos os modelos
    cat = tabela_categorica(pred, limiares)
    # grava
    cat.round(3).to_csv(res / "metricas_categoricas.csv", index=False)
    # metadados das figuras
    meta = {
        # cortes da divisão
        "train_end": str(cfg.data.train_end),
        "val_end": str(cfg.data.val_end),
        "gap_days": cfg.data.gap_days,
        # P90 do treino
        "p90": p90,
        # limiares
        "limiares": limiares,
        # estações da média
        "estacoes_sp5": ESTACOES_SP5,
        # bootstrap
        "block_days": cfg.block_days,
        "n_boot": cfg.n_boot,
    }
    # grava
    (res / "figuras_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    # registro
    print(f"dados das figuras em {res}/")


def carregar(res: Path) -> Dados:
    """Lê os arquivos gravados por ``preparar`` e pelo ``rodar_media.py``."""
    # pasta de resultados
    res = Path(res)
    # tabela diária
    diaria = pd.read_csv(res / "tabela_diaria.csv", index_col="date", parse_dates=["date"])
    # estações
    estacoes = pd.read_csv(res / "estacoes_diarias.csv", index_col="date", parse_dates=["date"])
    # tabela de estações do pm25bench (vem junto com o pacote, sem dados externos)
    from pm25bench.data import stations

    # só as estações com série
    info = stations().loc[[int(c) for c in estacoes.columns]]
    # previsões
    pred = pd.read_csv(res / "predictions.csv", parse_dates=["issue_date", "target_date"])
    # metadados
    meta = json.loads((res / "figuras_meta.json").read_text(encoding="utf-8"))
    # pacote
    return Dados(
        diaria=diaria,
        estacoes=estacoes,
        info=info,
        variaveis=pd.read_csv(res / "variaveis_treino.csv"),
        pred=pred,
        scores=pd.read_csv(res / "scores.csv"),
        dif=pd.read_csv(res / "diferenca_pareada.csv"),
        skill=pd.read_csv(res / "skill.csv"),
        cat=pd.read_csv(res / "metricas_categoricas.csv"),
        meta=meta,
    )


def triangulo(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Parte abaixo da diagonal de uma matriz de correlação, e os textos das células.

    Tira a primeira linha e a última coluna (que só teriam a diagonal), então o mapa de
    calor usa ``nomes[1:]`` nas linhas e ``nomes[:-1]`` nas colunas.
    """
    # submatriz sem a primeira linha e a última coluna
    sub = r[1:, :-1]
    # mantém a diagonal desta submatriz e o que está abaixo dela
    z = np.where(np.tril(np.ones_like(sub, dtype=bool)), sub, np.nan)
    # texto com duas casas e vírgula decimal (vazio fora do triângulo)
    texto = np.array(
        [["" if np.isnan(v) else f"{v:.2f}".replace(".", ",") for v in linha] for linha in z]
    )
    # devolve
    return z, texto


def nome_curto(nome: str) -> str:
    """Encurta o nome da estação da CETESB para os eixos (``Cid.Universitária-USP-Ipen``)."""
    # tira os complementos depois do hífen e os pontos de abreviação
    return nome.split("-")[0].replace(".", ". ").replace("  ", " ").strip()


# ====================================================================== exploração


def fig_mapa(d: Dados) -> go.Figure:
    """Mapa: município, estações (as 5 da média coloridas pela média) e a grade do CAMS."""
    # contorno do município
    geo = json.loads(CONTORNO.read_text(encoding="utf-8"))
    # geometria (polígono ou multipolígono)
    geom = geo["features"][0]["geometry"]
    # anéis externos
    aneis = (
        [geom["coordinates"][0]]
        if geom["type"] == "Polygon"
        else [p[0] for p in geom["coordinates"]]
    )
    # figura
    fig = go.Figure()
    # percorre os anéis do contorno
    for i, anel in enumerate(aneis):
        # longitudes e latitudes
        lon, lat = zip(*anel, strict=True)
        # polígono preenchido
        fig.add_trace(
            go.Scatter(
                x=lon,
                y=lat,
                fill="toself",
                fillcolor=FUNDO2,
                line={"color": EIXO, "width": 1.5},
                name="município de São Paulo",
                hoverinfo="skip",
                showlegend=i == 0,
            )
        )
    # janela do mapa
    xlim, ylim = (-46.98, -46.28), (-24.06, -23.30)
    # bordas das células da grade (centro ± 0,2°)
    for x in sorted({round(c + s * 0.2, 1) for c in GRADE_LON for s in (-1, 1)}):
        # só as bordas dentro da janela
        if xlim[0] < x < xlim[1]:
            # linha vertical tracejada
            fig.add_shape(
                type="line",
                x0=x,
                x1=x,
                y0=ylim[0],
                y1=ylim[1],
                line={"color": APAGADO, "width": 1, "dash": "dash"},
                layer="below",
            )
    # bordas horizontais
    for y in sorted({round(c + s * 0.2, 1) for c in GRADE_LAT for s in (-1, 1)}):
        # só as bordas dentro da janela
        if ylim[0] < y < ylim[1]:
            # linha horizontal tracejada
            fig.add_shape(
                type="line",
                x0=xlim[0],
                x1=xlim[1],
                y0=y,
                y1=y,
                line={"color": APAGADO, "width": 1, "dash": "dash"},
                layer="below",
            )
    # centros da grade dentro da janela
    centros = [
        (la, lo)
        for la in GRADE_LAT
        for lo in GRADE_LON
        if xlim[0] < lo < xlim[1] and ylim[0] < la < ylim[1]
    ]
    # pontos da grade
    fig.add_trace(
        go.Scatter(
            x=[c[1] for c in centros],
            y=[c[0] for c in centros],
            mode="markers",
            marker={"symbol": "cross-thin", "size": 14, "line": {"color": TINTA2, "width": 2}},
            name="ponto da grade do CAMS (0,4°)",
            hovertemplate="ponto da grade do CAMS<br>lat %{y:.1f}°, lon %{x:.1f}°<extra></extra>",
        )
    )
    # estações da média
    sp5 = [str(e) for e in d.meta["estacoes_sp5"]]
    # período com previsão (2015 em diante), para médias comparáveis
    periodo = d.estacoes.loc["2015-01-01":]
    # fração de dias válidos de 2011 a 2025
    validos = d.estacoes.loc["2011-01-01":"2025-12-31"].notna().mean()
    # demais estações do município
    outras = [c for c in d.estacoes.columns if c not in sp5]
    # estações fora da média
    fig.add_trace(
        go.Scatter(
            x=d.info.loc[[int(c) for c in outras], "lon"],
            y=d.info.loc[[int(c) for c in outras], "lat"],
            mode="markers",
            marker={"size": 9, "color": FUNDO, "line": {"color": APAGADO, "width": 1.5}},
            name="outras estações CETESB",
            customdata=np.column_stack(
                [
                    [d.info.loc[int(c), "estacao"] for c in outras],
                    outras,
                    [100 * validos[c] for c in outras],
                ]
            ),
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>dias válidos 2011–2025: %{customdata[2]:.0f}%<extra></extra>",
        )
    )
    # média de cada estação da média, de 2015 em diante
    medias = periodo[sp5].mean()
    # estações da média, coloridas pela média de MP2,5
    fig.add_trace(
        go.Scatter(
            x=d.info.loc[[int(c) for c in sp5], "lon"],
            y=d.info.loc[[int(c) for c in sp5], "lat"],
            mode="markers+text",
            marker={
                "size": 20,
                "color": medias.values,
                "colorscale": SEQUENCIAL_MARCA,
                "line": {"color": "white", "width": 2},
                "colorbar": {
                    "title": {"text": "média<br>µg/m³", "font": {"size": 12}},
                    "thickness": 12,
                    "len": 0.6,
                    "outlinewidth": 0,
                },
            },
            text=[nome_curto(d.info.loc[int(c), "estacao"]) for c in sp5],
            textposition=[
                "bottom center",
                "top center",
                "middle right",
                "middle left",
                "top right",
            ],
            textfont={"size": 12, "color": TINTA},
            name="estações da média (5)",
            customdata=np.column_stack(
                [
                    [d.info.loc[int(c), "estacao"] for c in sp5],
                    sp5,
                    medias.values,
                    periodo[sp5].quantile(0.9).values,
                    [100 * validos[c] for c in sp5],
                ]
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                "média 2015–2025: %{customdata[2]:.1f} µg/m³<br>"
                "P90: %{customdata[3]:.1f} µg/m³<br>"
                "dias válidos 2011–2025: %{customdata[4]:.0f}%<extra></extra>"
            ),
        )
    )
    # eixos em graus, com a mesma escala em km nas duas direções
    fig.update_xaxes(range=xlim, title="longitude (°)", showgrid=False)
    # 1° de latitude é maior que 1° de longitude a 23,6° S
    fig.update_yaxes(
        range=ylim,
        title="latitude (°)",
        showgrid=False,
        scaleanchor="x",
        scaleratio=1 / np.cos(np.radians(23.6)),
    )
    # títulos
    titulo(
        fig,
        "Onde ficam as estações, e como caem na grade do CAMS?",
        "Linhas tracejadas: células de 0,4° (≈ 41 × 44 km). A previsão é interpolada em cada estação a partir dos 4 pontos vizinhos.",
    )
    # legenda embaixo
    legenda_embaixo(fig, y=-0.1)
    # tamanho
    fig.update_layout(width=820, height=800)
    # devolve
    return fig


def fig_ausentes(d: Dados) -> go.Figure:
    """Mapa de calor da fração de dias válidos por estação e mês, 2011–2025."""
    # período da divisão do grupo
    est = d.estacoes.loc["2011-01-01":"2025-12-31"]
    # estações da média
    sp5 = [str(e) for e in d.meta["estacoes_sp5"]]
    # demais, da mais completa para a menos completa (só as que têm algum dado)
    outras = est.drop(columns=sp5).notna().mean().sort_values(ascending=False)
    # ordem das linhas: média, as 5 e as outras
    ordem = sp5 + [c for c in outras.index if outras[c] > 0]
    # fração de dias válidos por mês
    mensal = est[ordem].notna().resample("MS").mean()
    # linha da média das 5 estações
    media = d.diaria["obs"].loc["2011-01-01":"2025-12-31"].notna().resample("MS").mean()
    # rótulos das linhas (as 5 da média com estrela)
    rotulos = ["<b>média das 5</b>"] + [
        ("★ " if c in sp5 else "") + f"{nome_curto(d.info.loc[int(c), 'estacao'])} ({c})"
        for c in ordem
    ]
    # matriz em porcentagem, uma linha por série
    z = np.vstack([media.values, mensal.T.values]) * 100
    # figura
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=mensal.index,
            y=rotulos,
            colorscale=SEQUENCIAL,
            zmin=0,
            zmax=100,
            xgap=1,
            ygap=2,
            colorbar={
                "title": {"text": "% de dias<br>válidos", "font": {"size": 12}},
                "thickness": 12,
                "outlinewidth": 0,
                "ticksuffix": "%",
            },
            hovertemplate="%{y}<br>%{x|%m/%Y}: %{z:.0f}% dos dias válidos<extra></extra>",
        )
    )
    # cortes da divisão
    for corte in [d.fim_treino, d.fim_val]:
        # linha vertical
        fig.add_vline(x=corte, line={"color": TINTA, "width": 1.5, "dash": "dot"})
    # nome de cada período, no meio dele, acima do mapa de calor
    for meio, texto in [("2016-07-01", "treino"), ("2022-07-01", "val."), ("2024-07-01", "teste")]:
        # rótulo
        fig.add_annotation(
            x=pd.Timestamp(meio),
            y=1.0,
            yref="paper",
            text=texto,
            showarrow=False,
            yanchor="bottom",
            font={"size": 12, "color": TINTA2},
        )
    # primeira linha em cima
    fig.update_yaxes(autorange="reversed", showgrid=False, ticks="")
    # anos no eixo x
    fig.update_xaxes(showgrid=False, dtick="M12", tickformat="%Y")
    # títulos
    titulo(
        fig,
        "Quais estações têm dados, e quando?",
        "Dia válido: pelo menos 18 das 24 horas. ★ = estações da média: as únicas com pelo menos 78% de dias válidos em 2015–2021 e no teste.",
    )
    # altura proporcional ao número de linhas
    fig.update_layout(width=1000, height=180 + 24 * len(rotulos), margin={"l": 230})
    # devolve
    return fig


def fig_serie_mensal(d: Dados) -> go.Figure:
    """Série de 2015 a 2025: médias mensais (e diárias, ocultas) da observação e do CAMS."""
    # período com previsão
    df = d.diaria.loc[d.diaria["fc_pm2_5_l0"].first_valid_index() :]
    # médias mensais
    m = df[["obs", "fc_pm2_5_l0"]].resample("MS").mean()
    # figura
    fig = go.Figure()
    # faixa da validação
    fig.add_vrect(
        x0=d.fim_treino,
        x1=d.fim_val,
        fillcolor=FUNDO2,
        line_width=0,
        layer="below",
        annotation_text="validação",
        annotation_position="top left",
        annotation_font={"size": 11, "color": TINTA2},
    )
    # faixa do teste
    fig.add_vrect(
        x0=d.fim_val,
        x1=df.index.max(),
        fillcolor=GRADE,
        line_width=0,
        layer="below",
        annotation_text="teste",
        annotation_position="top left",
        annotation_font={"size": 11, "color": TINTA2},
    )
    # séries diárias (ocultas; clique na legenda para mostrar)
    for col, cor, nome in [
        ("obs", TINTA, "observado (diário)"),
        ("fc_pm2_5_l0", COR["forecast_raw"], "CAMS bruto (diário)"),
    ]:
        # linha fina e translúcida
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                mode="lines",
                line={"color": rgba(cor, 0.35), "width": 1},
                name=nome,
                visible="legendonly",
                hovertemplate=f"{nome}: %{{y:.1f}} µg/m³<extra></extra>",
            )
        )
    # médias mensais
    for col, cor, nome in [
        ("obs", TINTA, "observado (média de 5 estações)"),
        ("fc_pm2_5_l0", COR["forecast_raw"], "CAMS bruto, lead 0"),
    ]:
        # linha com marcador pequeno
        fig.add_trace(
            go.Scatter(
                x=m.index,
                y=m[col],
                mode="lines+markers",
                line={"color": cor, "width": 2.2, "shape": "spline", "smoothing": 0.4},
                marker={"size": 5},
                name=nome,
                hovertemplate=f"{nome}: %{{y:.1f}} µg/m³<extra></extra>",
            )
        )
    # troca de versão do CAMS
    fig.add_vline(x=TROCA_VERSAO, line={"color": TINTA2, "width": 1.2, "dash": "dash"})
    # anotação da troca
    fig.add_annotation(
        x=TROCA_VERSAO,
        y=0.97,
        yref="paper",
        text="troca de versão<br>do CAMS (25/01/2017)",
        showarrow=False,
        xanchor="right",
        xshift=-6,
        yanchor="top",
        align="right",
        font={"size": 11, "color": TINTA2},
    )
    # eixo y
    fig.update_yaxes(title="MP2,5 (µg/m³)", rangemode="tozero")
    # eixo x com seletor de período
    fig.update_xaxes(
        rangeslider={"visible": True, "thickness": 0.07, "bgcolor": FUNDO2}, hoverformat="%m/%Y"
    )
    # títulos
    titulo(
        fig,
        "O viés da previsão do CAMS é estável no tempo?",
        "Médias mensais de 2015 a 2025. Clique na legenda para ver as séries diárias; arraste a barra de baixo para aproximar.",
    )
    # hover com todas as séries no mesmo mês
    fig.update_layout(hovermode="x unified", width=1000, height=520)
    # devolve
    return fig


def fig_distribuicao(d: Dados) -> go.Figure:
    """Histograma da observação com percentis, e gráfico Q-Q observação × CAMS por regime."""
    # observação diária de 2011 a 2025
    obs = d.diaria["obs"].loc["2011-01-01":"2025-12-31"].dropna()
    # dois painéis
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.55, 0.45],
        horizontal_spacing=0.1,
        subplot_titles=[
            "distribuição do observado (2011–2025)",
            "quantis: CAMS × observado, mesmos dias",
        ],
    )
    # histograma da observação
    fig.add_trace(
        go.Histogram(
            x=obs,
            xbins={"start": 0, "size": 2},
            marker={"color": rgba(TINTA, 0.55), "line": {"color": FUNDO, "width": 1}},
            name="observado (dias)",
            hovertemplate="%{x} µg/m³: %{y} dias<extra></extra>",
        ),
        row=1,
        col=1,
    )
    # percentis marcados
    for q, dash in [(0.5, "dot"), (0.9, "dash"), (0.99, "longdash")]:
        # valor do percentil
        v = float(obs.quantile(q))
        # linha vertical
        fig.add_vline(x=v, line={"color": TINTA2, "width": 1.2, "dash": dash}, row=1, col=1)
        # rótulo no topo
        fig.add_annotation(
            x=v,
            y=1,
            yref="y domain",
            text=f"P{q * 100:g}<br>{v:.0f}".replace(".", ","),
            showarrow=False,
            xanchor="left",
            xshift=4,
            yanchor="top",
            align="left",
            font={"size": 11, "color": TINTA2},
            row=1,
            col=1,
        )
    # percentis do gráfico Q-Q
    qs = np.arange(0.01, 1.0, 0.01)
    # maior valor mostrado
    topo = 0.0
    # percorre os regimes do CAMS
    for antes, cor, simbolo, nome in [
        (True, CAMS_ANTES, "circle-open", "CAMS até 24/01/2017"),
        (False, CAMS_DEPOIS, "circle", "CAMS a partir de 25/01/2017"),
    ]:
        # dias com observação e previsão no regime
        dd = d.diaria[["obs", "fc_pm2_5_l0"]].dropna()
        # filtro do regime
        dd = dd[(dd.index < TROCA_VERSAO) if antes else (dd.index >= TROCA_VERSAO)]
        # quantis da observação e do CAMS
        qo, qf = dd["obs"].quantile(qs).values, dd["fc_pm2_5_l0"].quantile(qs).values
        # maior valor
        topo = max(topo, qo.max(), qf.max())
        # pontos do Q-Q
        fig.add_trace(
            go.Scatter(
                x=qo,
                y=qf,
                mode="markers",
                marker={
                    "color": cor,
                    "size": 7,
                    "symbol": simbolo,
                    "line": {"width": 1.5, "color": cor},
                },
                name=nome,
                customdata=(qs * 100).round(),
                hovertemplate="P%{customdata:.0f}: observado %{x:.1f}, CAMS %{y:.1f} µg/m³<extra>"
                + nome
                + "</extra>",
            ),
            row=1,
            col=2,
        )
    # linha 1:1
    fig.add_trace(
        go.Scatter(
            x=[0, topo],
            y=[0, topo],
            mode="lines",
            line={"color": APAGADO, "dash": "dash", "width": 1},
            name="CAMS = observado",
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
    # eixos do histograma
    fig.update_xaxes(title="MP2,5 diário (µg/m³)", row=1, col=1)
    # eixo y do histograma
    fig.update_yaxes(title="número de dias", row=1, col=1)
    # eixos do Q-Q
    fig.update_xaxes(title="quantil do observado (µg/m³)", row=1, col=2)
    # eixo y do Q-Q
    fig.update_yaxes(title="quantil do CAMS (µg/m³)", row=1, col=2)
    # títulos
    titulo(
        fig,
        "Como se distribui o MP2,5, e o CAMS reproduz essa distribuição?",
        "À direita, cada ponto é um percentil (1 a 99). Acima da linha tracejada, o CAMS superestima aquele percentil.",
    )
    # legenda embaixo
    legenda_embaixo(fig)
    # tamanho
    fig.update_layout(width=1000, height=520, bargap=0.05)
    # devolve
    return fig


def fig_boxplots(d: Dados) -> go.Figure:
    """Boxplots por mês e por dia da semana: observado e CAMS, de 25/01/2017 em diante."""
    # dias com os dois valores no regime atual do CAMS
    dd = d.diaria[["obs", "fc_pm2_5_l0"]].dropna().loc[TROCA_VERSAO:]
    # dois painéis
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.7, 0.3],
        shared_yaxes=True,
        horizontal_spacing=0.03,
        subplot_titles=["por mês", "por dia da semana"],
    )
    # percorre as duas séries
    for col, cor, nome in [
        ("obs", TINTA, "observado"),
        ("fc_pm2_5_l0", COR["forecast_raw"], "CAMS bruto, lead 0"),
    ]:
        # por mês
        fig.add_trace(
            go.Box(
                x=[MESES[m - 1] for m in dd.index.month],
                y=dd[col],
                name=nome,
                legendgroup=nome,
                marker={"color": cor, "size": 3, "opacity": 0.6},
                line={"color": cor, "width": 1.5},
                fillcolor=rgba(cor, 0.18),
                boxpoints="outliers",
                offsetgroup=nome,
                hovertemplate="%{x}: %{y:.1f} µg/m³<extra>" + nome + "</extra>",
            ),
            row=1,
            col=1,
        )
        # por dia da semana
        fig.add_trace(
            go.Box(
                x=[DIAS_SEMANA[w] for w in dd.index.day_of_week],
                y=dd[col],
                name=nome,
                legendgroup=nome,
                showlegend=False,
                marker={"color": cor, "size": 3, "opacity": 0.6},
                line={"color": cor, "width": 1.5},
                fillcolor=rgba(cor, 0.18),
                boxpoints="outliers",
                offsetgroup=nome,
                hovertemplate="%{x}: %{y:.1f} µg/m³<extra>" + nome + "</extra>",
            ),
            row=1,
            col=2,
        )
    # eixo y
    fig.update_yaxes(title="MP2,5 diário (µg/m³)", row=1, col=1)
    # ordem dos meses
    fig.update_xaxes(categoryorder="array", categoryarray=MESES, row=1, col=1)
    # ordem dos dias
    fig.update_xaxes(categoryorder="array", categoryarray=DIAS_SEMANA, row=1, col=2)
    # títulos
    titulo(
        fig,
        "Como o MP2,5 varia ao longo do ano e da semana?",
        "25/01/2017 a 2025, dias com observação e previsão. Caixa: P25 a P75; traço: mediana; pontos: dias fora de 1,5 × a altura da caixa.",
    )
    # legenda embaixo
    legenda_embaixo(fig, y=-0.1)
    # caixas lado a lado
    fig.update_layout(boxmode="group", boxgap=0.25, boxgroupgap=0.1, width=1000, height=540)
    # devolve
    return fig


def fig_limiares_ano(d: Dados) -> go.Figure:
    """Dias por ano com o observado acima de cada limiar."""
    # observação de 2011 a 2025
    obs = d.diaria["obs"].loc["2011-01-01":"2025-12-31"]
    # dias válidos por ano
    validos = obs.notna().groupby(obs.index.year).sum()
    # só os anos com algum dia válido (a média das 5 começa em 2013)
    validos = validos[validos > 0]
    # observação desses anos
    obs = obs[obs.index.year.isin(validos.index)]
    # figura
    fig = go.Figure()
    # tons da escala ordinal (limiar mais alto, mais escuro)
    tons = {15.0: "#a99eec", 25.0: "#7b6fde", 50.0: "#3f3592"}
    # percorre os limiares
    for thr in d.meta["limiares"]:
        # dias acima do limiar em cada ano
        n = (obs >= thr).groupby(obs.index.year).sum()
        # barras
        fig.add_trace(
            go.Bar(
                x=n.index,
                y=n.values,
                name=f"≥ {thr:g} µg/m³",
                marker={"color": tons.get(thr, TINTA2)},
                customdata=np.column_stack([validos.values, 100 * n.values / validos.values]),
                hovertemplate=f"%{{x}}: %{{y}} dias ≥ {thr:g} µg/m³<br>(%{{customdata[1]:.0f}}% de %{{customdata[0]}} dias válidos)<extra></extra>",
            )
        )
    # dias válidos
    ok = obs.dropna()
    # maior valor de cada ano, numa linha separada no hover
    maximo = ok.groupby(ok.index.year).agg(["max", "idxmax"])
    # marcador invisível com o dia mais poluído do ano
    fig.add_trace(
        go.Scatter(
            x=maximo.index,
            y=[0] * len(maximo),
            mode="markers",
            marker={"opacity": 0},
            showlegend=False,
            customdata=np.column_stack(
                [maximo["max"].values, maximo["idxmax"].dt.strftime(DATA).values]
            ),
            hovertemplate="dia mais poluído de %{x}: %{customdata[0]:.1f} µg/m³ em %{customdata[1]}<extra></extra>",
        )
    )
    # eixos
    fig.update_xaxes(dtick=1, title="ano")
    # eixo y
    fig.update_yaxes(title="dias no ano")
    # títulos
    titulo(
        fig,
        "Quantos dias por ano passam dos limiares de qualidade do ar?",
        "Média das 5 estações. 15 µg/m³: diretriz diária da OMS; 25 e 50 µg/m³: limiares usados no benchmark. Passe o mouse para ver o dia mais poluído do ano.",
    )
    # barras agrupadas e hover por ano
    fig.update_layout(
        barmode="group", bargap=0.2, bargroupgap=0.05, hovermode="x unified", width=1000, height=480
    )
    # devolve
    return fig


def fig_bland_altman(d: Dados) -> go.Figure:
    """Bland-Altman no treino: média (x) contra diferença CAMS − observação (y), por regime."""
    # dias do treino com observação e previsão
    dd = d.treino[["obs", "fc_pm2_5_l0"]].dropna()
    # figura
    fig = go.Figure()
    # percorre os regimes
    for antes, cor, simbolo, nome in [
        (True, CAMS_ANTES, "circle-open", "até 24/01/2017"),
        (False, CAMS_DEPOIS, "circle", "a partir de 25/01/2017"),
    ]:
        # dias do regime
        r = dd[(dd.index < TROCA_VERSAO) if antes else (dd.index >= TROCA_VERSAO)]
        # eixo x: média das duas medidas
        x = (r["obs"] + r["fc_pm2_5_l0"]) / 2
        # eixo y: erro do CAMS
        y = r["fc_pm2_5_l0"] - r["obs"]
        # pontos pequenos e translúcidos
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="markers",
                marker={"color": cor, "size": 5, "opacity": 0.45, "symbol": simbolo},
                name=f"dias {nome}",
                legendgroup=nome,
                customdata=np.column_stack([r.index.strftime(DATA), r["obs"], r["fc_pm2_5_l0"]]),
                hovertemplate="%{customdata[0]}<br>observado %{customdata[1]:.1f}, CAMS %{customdata[2]:.1f} µg/m³<br>erro %{y:+.1f}<extra></extra>",
            )
        )
        # média do erro por decil de x
        faixas = pd.qcut(x, 10, duplicates="drop")
        # média de x e de y em cada faixa
        g = pd.DataFrame({"x": x, "y": y}).groupby(faixas, observed=True).mean()
        # linha das médias por faixa
        fig.add_trace(
            go.Scatter(
                x=g["x"],
                y=g["y"],
                mode="lines+markers",
                line={"color": cor, "width": 3},
                marker={"size": 8, "symbol": "diamond", "line": {"color": "white", "width": 1}},
                name=f"erro médio por decil, {nome}",
                legendgroup=nome,
                hovertemplate="nível ≈ %{x:.1f} µg/m³: erro médio %{y:+.1f}<extra></extra>",
            )
        )
    # referência em zero
    fig.add_hline(y=0, line={"color": APAGADO, "width": 1.2})
    # eixos
    fig.update_xaxes(title="(observado + CAMS) / 2  (µg/m³)")
    # eixo y
    fig.update_yaxes(title="CAMS − observado  (µg/m³)")
    # títulos
    titulo(
        fig,
        "O erro do CAMS é aditivo ou multiplicativo?",
        "Treino (2015–2021). Erro aditivo = faixa horizontal; erro multiplicativo = leque que se abre com o nível.",
    )
    # legenda embaixo, em duas colunas
    legenda_embaixo(fig, y=-0.15)
    # tamanho
    fig.update_layout(width=900, height=600)
    # devolve
    return fig


def fig_ciclo_sazonal(d: Dados) -> go.Figure:
    """Média por mês do ano no treino: observado (com faixa P25–P75) e CAMS por regime."""
    # dias do treino com previsão
    dd = d.treino.dropna(subset=["fc_pm2_5_l0"])
    # meses
    x = MESES
    # quartis da observação por mês
    q = dd["obs"].groupby(dd.index.month).quantile([0.25, 0.75]).unstack()
    # figura
    fig = go.Figure()
    # limite inferior da faixa
    fig.add_trace(
        go.Scatter(
            x=x, y=q[0.25], mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"
        )
    )
    # faixa P25–P75 da observação
    fig.add_trace(
        go.Scatter(
            x=x,
            y=q[0.75],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=rgba(TINTA, 0.12),
            name="observado, P25–P75",
            hoverinfo="skip",
        )
    )
    # média da observação
    fig.add_trace(
        go.Scatter(
            x=x,
            y=dd["obs"].groupby(dd.index.month).mean(),
            mode="lines+markers",
            line={"color": TINTA, "width": 2.5, "shape": "spline", "smoothing": 0.5},
            marker={"size": 7},
            name="observado (média)",
            hovertemplate="observado: %{y:.1f} µg/m³<extra></extra>",
        )
    )
    # CAMS em cada regime
    for antes, cor, dash, nome in [
        (True, CAMS_ANTES, "dot", "CAMS até 24/01/2017"),
        (False, CAMS_DEPOIS, "solid", "CAMS a partir de 25/01/2017"),
    ]:
        # dias do regime
        r = dd[(dd.index < TROCA_VERSAO) if antes else (dd.index >= TROCA_VERSAO)]
        # média mensal da previsão
        fig.add_trace(
            go.Scatter(
                x=x,
                y=r["fc_pm2_5_l0"].groupby(r.index.month).mean(),
                mode="lines+markers",
                line={
                    "color": cor,
                    "width": 2.5,
                    "dash": dash,
                    "shape": "spline",
                    "smoothing": 0.5,
                },
                marker={"size": 7, "symbol": "square"},
                name=nome,
                hovertemplate=f"{nome}: %{{y:.1f}} µg/m³<extra></extra>",
            )
        )
    # eixo y
    fig.update_yaxes(title="MP2,5 (µg/m³)", rangemode="tozero")
    # títulos
    titulo(
        fig,
        "O viés do CAMS depende da época do ano?",
        "Treino (2015–2021), média de cada mês do ano. A faixa cinza mostra onde ficam metade dos dias observados.",
    )
    # hover por mês; legenda na ordem dos traços
    fig.update_layout(hovermode="x unified", legend_traceorder="normal", width=900, height=500)
    # devolve
    return fig


def fig_correlacao_estacoes(d: Dados) -> go.Figure:
    """Correlação diária entre as 5 estações e o nível de cada uma (variabilidade espacial)."""
    # estações da média
    sp5 = [str(e) for e in d.meta["estacoes_sp5"]]
    # dias de 2015 a 2025 com as 5 estações válidas (comparação justa)
    comum = d.estacoes.loc["2015-01-01":"2025-12-31", sp5].dropna()
    # nomes curtos
    nomes = [nome_curto(d.info.loc[int(c), "estacao"]) for c in sp5]
    # correlação de Pearson
    r = comum.corr().values
    # dois painéis
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.55, 0.45],
        horizontal_spacing=0.2,
        subplot_titles=[
            f"correlação diária ({len(comum)} dias com as 5)",
            "nível de cada estação, mesmos dias",
        ],
    )
    # só abaixo da diagonal (a diagonal é 1 e o triângulo de cima repete)
    z, texto = triangulo(r)
    # mapa de calor (escala sequencial: as correlações são todas altas e positivas)
    fig.add_trace(
        go.Heatmap(
            z=z,
            x=nomes[:-1],
            y=nomes[1:],
            zmin=0.7,
            zmax=1,
            colorscale=SEQUENCIAL,
            xgap=3,
            ygap=3,
            text=texto,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorbar={
                "title": {"text": "r", "font": {"size": 12}},
                "thickness": 10,
                "len": 0.7,
                "x": 0.4,
                "outlinewidth": 0,
            },
            hovertemplate="%{y} × %{x}: r = %{z:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    # estatísticas de cada estação
    for est, ton, simbolo, nome in [
        ("mean", "#a99eec", "circle", "média"),
        (0.9, "#3f3592", "diamond", "P90"),
    ]:
        # valor por estação
        v = comum.mean() if est == "mean" else comum.quantile(0.9)
        # pontos
        fig.add_trace(
            go.Scatter(
                x=v.values,
                y=nomes,
                mode="markers",
                marker={
                    "color": ton,
                    "size": 13,
                    "symbol": simbolo,
                    "line": {"color": "white", "width": 1.5},
                },
                name=nome,
                hovertemplate="%{y}: " + nome + " %{x:.1f} µg/m³<extra></extra>",
            ),
            row=1,
            col=2,
        )
    # média das 5 (a linha de referência do painel)
    fig.add_vline(
        x=float(comum.mean(axis=1).mean()), line={"color": APAGADO, "dash": "dash"}, row=1, col=2
    )
    # ordem das estações nos dois painéis
    fig.update_yaxes(autorange="reversed", showgrid=False, row=1, col=1)
    # sem grade no mapa de calor
    fig.update_xaxes(showgrid=False, tickangle=-30, row=1, col=1)
    # mesma ordem no painel da direita
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    # eixo x da direita
    fig.update_xaxes(title="MP2,5 (µg/m³); tracejado: média das 5", row=1, col=2)
    # títulos
    titulo(
        fig,
        "As 5 estações variam juntas? E em que nível?",
        "2015–2025. Correlação alta e níveis diferentes: o dia a dia é regional, mas cada estação tem seu viés local.",
    )
    # legenda embaixo
    legenda_embaixo(fig, y=-0.2)
    # tamanho
    fig.update_layout(width=1000, height=520, margin={"l": 150})
    # devolve
    return fig


def fig_correlacao_variaveis(d: Dados) -> go.Figure:
    """Correlação entre as variáveis dos modelos e o alvo, nas amostras de treino (lead 1)."""
    # nomes legíveis
    v = d.variaveis.rename(columns=NOME_VARIAVEL)
    # correlação de Pearson
    r = v.corr().values
    # só abaixo da diagonal
    z, texto = triangulo(r)
    # figura
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(v.columns)[:-1],
            y=list(v.columns)[1:],
            zmin=-1,
            zmax=1,
            colorscale=DIVERGENTE,
            xgap=3,
            ygap=3,
            text=texto,
            texttemplate="%{text}",
            textfont={"size": 13},
            colorbar={
                "title": {"text": "r", "font": {"size": 12}},
                "thickness": 12,
                "outlinewidth": 0,
            },
            hovertemplate="%{y} × %{x}: r = %{z:.2f}<extra></extra>",
        )
    )
    # ordem de cima para baixo
    fig.update_yaxes(autorange="reversed", showgrid=False)
    # rótulos inclinados
    fig.update_xaxes(showgrid=False, tickangle=-35)
    # títulos
    titulo(
        fig,
        "O que cada variável dos modelos diz sobre o alvo?",
        f"Amostras de treino, lead 1 (n = {len(v)}). Última linha: correlação de cada variável com o MP2,5 observado no dia alvo.",
    )
    # tamanho
    fig.update_layout(width=860, height=700, margin={"l": 190, "b": 150})
    # devolve
    return fig


def fig_autocorrelacao(d: Dados) -> go.Figure:
    """Autocorrelação da anomalia diária (e da série bruta) no treino."""
    # observação diária do treino
    obs = d.treino["obs"]
    # anomalia: tira a média de cada mês do ano
    anom = obs - obs.groupby(obs.index.month).transform("mean")
    # defasagens de 1 a 30 dias
    lags = np.arange(1, 31)
    # autocorrelação da anomalia
    acf = [anom.autocorr(k) for k in lags]
    # autocorrelação da série bruta (com a sazonalidade)
    acf_bruta = [obs.autocorr(k) for k in lags]
    # faixa de 95% para ruído branco
    faixa = 1.96 / np.sqrt(anom.notna().sum())
    # figura
    fig = go.Figure()
    # faixa de significância
    fig.add_hrect(y0=-faixa, y1=faixa, fillcolor=GRADE, line_width=0, layer="below")
    # barras da anomalia
    fig.add_trace(
        go.Bar(
            x=lags,
            y=acf,
            marker={"color": COR["gbm_previsao"]},
            width=0.6,
            name="anomalia (sem o ciclo anual)",
            hovertemplate="defasagem %{x} dias: %{y:.2f}<extra>anomalia</extra>",
        )
    )
    # linha da série bruta
    fig.add_trace(
        go.Scatter(
            x=lags,
            y=acf_bruta,
            mode="lines",
            line={"color": TINTA2, "width": 1.5, "dash": "dot"},
            name="série bruta (com o ciclo anual)",
            hovertemplate="defasagem %{x} dias: %{y:.2f}<extra>série bruta</extra>",
        )
    )
    # bloco do bootstrap e intervalo entre conjuntos
    fig.add_vline(x=7, line={"color": TINTA, "width": 1.2, "dash": "dash"})
    # anotação
    fig.add_annotation(
        x=7,
        y=0.95,
        yref="paper",
        text="7 dias: blocos do bootstrap<br>e intervalo entre conjuntos",
        showarrow=False,
        xanchor="left",
        xshift=6,
        align="left",
        font={"size": 11, "color": TINTA2},
    )
    # rótulo da faixa
    fig.add_annotation(
        x=26,
        y=faixa,
        text="faixa de 95% de um ruído sem memória",
        showarrow=False,
        yanchor="bottom",
        font={"size": 11, "color": TINTA2},
    )
    # eixos
    fig.update_xaxes(title="defasagem (dias)", dtick=5)
    # eixo y
    fig.update_yaxes(title="autocorrelação")
    # títulos
    titulo(
        fig,
        "Por quantos dias o MP2,5 depende de si mesmo?",
        "Treino. A anomalia (observado − média do mês) mostra a memória do tempo; a série bruta inclui o ciclo anual e cai devagar.",
    )
    # tamanho
    fig.update_layout(width=900, height=480)
    # devolve
    return fig


# ====================================================================== resultados


def fig_erro_por_lead(d: Dados) -> go.Figure:
    """MAE (com IC 95%), RMSE e viés por lead, um traço por método."""
    # três painéis
    fig = make_subplots(
        rows=1,
        cols=3,
        horizontal_spacing=0.08,
        subplot_titles=["MAE (IC 95%)", "RMSE", "viés (previsão − observado)"],
    )
    # percorre os métodos na ordem fixa
    for m in ORDEM:
        # linhas do método, em ordem de lead
        s = d.scores[d.scores["model"] == m].sort_values("lead")
        # faixa do IC do MAE (limite inferior)
        fig.add_trace(
            go.Scatter(
                x=s["lead"],
                y=s["mae_lo"],
                mode="lines",
                line={"width": 0},
                legendgroup=m,
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        # faixa do IC do MAE (limite superior, preenchido até o inferior)
        fig.add_trace(
            go.Scatter(
                x=s["lead"],
                y=s["mae_hi"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=rgba(COR[m], 0.15),
                legendgroup=m,
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
        # percorre as três métricas
        for j, (col, unidade) in enumerate(
            [("mae", "MAE"), ("rmse", "RMSE"), ("bias", "viés")], start=1
        ):
            # linha com marcador
            fig.add_trace(
                go.Scatter(
                    x=s["lead"],
                    y=s[col],
                    mode="lines+markers",
                    line={"color": COR[m], "width": 2.2},
                    marker={"symbol": MARCA[m], "size": 9, "line": {"color": "white", "width": 1}},
                    name=ROTULO[m],
                    legendgroup=m,
                    showlegend=j == 1,
                    hovertemplate=f"{ROTULO[m]}, lead %{{x}}: {unidade} %{{y:.2f}} µg/m³<extra></extra>",
                ),
                row=1,
                col=j,
            )
    # zero no painel do viés
    fig.add_hline(y=0, line={"color": APAGADO, "width": 1}, row=1, col=3)
    # leads inteiros
    fig.update_xaxes(title="lead (dias)", tickvals=LEADS)
    # MAE e RMSE a partir de zero
    fig.update_yaxes(rangemode="tozero", row=1, col=1)
    # RMSE a partir de zero
    fig.update_yaxes(rangemode="tozero", row=1, col=2)
    # unidade
    fig.update_yaxes(title="µg/m³", row=1, col=1)
    # títulos
    titulo(
        fig,
        "Quanto cada método erra, e como o erro cresce com o horizonte?",
        "Teste 2023–2025, 756 rodadas. Clique num método na legenda para escondê-lo; dois cliques para vê-lo sozinho.",
    )
    # legenda embaixo
    legenda_embaixo(fig, y=-0.2)
    # tamanho
    fig.update_layout(width=1050, height=500)
    # devolve
    return fig


def fig_diferenca_pareada(d: Dados) -> go.Figure:
    """RMSE(A) − RMSE(LightGBM) por lead, com IC 95% pareado, em todos os dias e acima do P90."""
    # modelos comparados com o GBM
    comparados = ["linear_previsao", "dom_previsao", "persistence"]
    # três painéis, mesmo eixo y
    fig = make_subplots(
        rows=1,
        cols=3,
        shared_yaxes=True,
        horizontal_spacing=0.04,
        subplot_titles=[f"{ROTULO[m]} − LightGBM" for m in comparados],
    )
    # percorre comparações
    for j, m in enumerate(comparados, start=1):
        # duas séries: todos os dias e extremos
        for dias, desl, aberto, nome in [
            ("todos", -0.1, False, "todos os dias"),
            ("obs>P90", 0.1, True, f"só dias com obs > P90 ({d.meta['p90']:.0f} µg/m³)"),
        ]:
            # linhas da comparação
            t = d.dif[(d.dif["modelo"] == m) & (d.dif["dias"] == dias)].sort_values("lead")
            # texto de significância
            sig = np.where(t["significativa"], "significativa", "não significativa (IC contém 0)")
            # ponto e barra do IC, na cor do modelo comparado
            fig.add_trace(
                go.Scatter(
                    x=t["lead"] + desl,
                    y=t["dif"],
                    mode="markers",
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": t["ic_hi"] - t["dif"],
                        "arrayminus": t["dif"] - t["ic_lo"],
                        "color": COR[m],
                        "thickness": 2,
                        "width": 5,
                    },
                    marker={
                        "color": FUNDO if aberto else COR[m],
                        "size": 10,
                        "symbol": "square" if aberto else "circle",
                        "line": {"color": COR[m], "width": 2},
                    },
                    name=nome,
                    legendgroup=dias,
                    showlegend=False,
                    customdata=np.column_stack([t["ic_lo"], t["ic_hi"], sig, t["n"]]),
                    hovertemplate=f"{ROTULO[m]} − LightGBM, {nome}<br>lead %{{x:.0f}}: %{{y:+.2f}} µg/m³<br>IC 95%: [%{{customdata[0]:.2f}}; %{{customdata[1]:.2f}}]<br>%{{customdata[2]}}, n = %{{customdata[3]}}<extra></extra>",
                ),
                row=1,
                col=j,
            )
        # referência em zero
        fig.add_hline(y=0, line={"color": TINTA2, "width": 1.2}, row=1, col=j)
    # legenda neutra (o estilo do marcador, não a cor, separa as duas séries)
    for aberto, nome in [
        (False, "todos os dias"),
        (True, f"só dias com obs > P90 ({d.meta['p90']:.0f} µg/m³)"),
    ]:
        # traço sem dados, só para a legenda
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={
                    "color": FUNDO if aberto else TINTA2,
                    "size": 10,
                    "symbol": "square" if aberto else "circle",
                    "line": {"color": TINTA2, "width": 2},
                },
                name=nome,
            )
        )
    # leads
    fig.update_xaxes(title="lead (dias)", tickvals=LEADS)
    # eixo y
    fig.update_yaxes(title="diferença de RMSE (µg/m³)<br>> 0: LightGBM erra menos", row=1, col=1)
    # títulos
    titulo(
        fig,
        "O LightGBM erra menos que os outros métodos?",
        f"Teste. IC 95% por bootstrap pareado em blocos de {d.meta['block_days']} dias ({d.meta['n_boot']} reamostras). Significativa quando a barra não cruza o zero.",
    )
    # legenda embaixo
    legenda_embaixo(fig, y=-0.2)
    # tamanho
    fig.update_layout(width=1050, height=500)
    # devolve
    return fig


def fig_skill(d: Dados) -> go.Figure:
    """MSESS por lead contra a climatologia e contra o CAMS bruto, com IC 95% pareado."""
    # referências
    paineis = [
        ("climatology", "referência: climatologia"),
        ("forecast_raw", "referência: CAMS bruto"),
    ]
    # dois painéis, mesmo eixo y
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.05,
        subplot_titles=[p[1] for p in paineis],
    )
    # métodos com legenda já mostrada
    mostrados: set[str] = set()
    # percorre os painéis
    for j, (ref, _) in enumerate(paineis, start=1):
        # linhas desta referência
        t = d.skill[d.skill["referencia"] == ref]
        # métodos presentes, na ordem fixa
        modelos = [m for m in ORDEM if m in set(t["modelo"])]
        # deslocamento horizontal para as barras não se sobreporem
        deslocs = np.linspace(-0.24, 0.24, len(modelos))
        # percorre os métodos
        for m, dx in zip(modelos, deslocs, strict=True):
            # linhas do método, em ordem de lead
            u = t[t["modelo"] == m].sort_values("lead")
            # ponto e IC
            fig.add_trace(
                go.Scatter(
                    x=u["lead"] + dx,
                    y=u["msess"],
                    mode="markers",
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": u["ic_hi"] - u["msess"],
                        "arrayminus": u["msess"] - u["ic_lo"],
                        "color": COR[m],
                        "thickness": 1.8,
                        "width": 4,
                    },
                    marker={
                        "color": COR[m],
                        "symbol": MARCA[m],
                        "size": 10,
                        "line": {"color": "white", "width": 1},
                    },
                    name=ROTULO[m],
                    legendgroup=m,
                    showlegend=m not in mostrados,
                    customdata=np.column_stack([u["lead"], u["ic_lo"], u["ic_hi"]]),
                    hovertemplate=f"{ROTULO[m]}, lead %{{customdata[0]}}<br>MSESS %{{y:.2f}} [%{{customdata[1]:.2f}}; %{{customdata[2]:.2f}}]<extra></extra>",
                ),
                row=1,
                col=j,
            )
            # registra a legenda
            mostrados.add(m)
        # referência em zero
        fig.add_hline(y=0, line={"color": TINTA2, "width": 1.2}, row=1, col=j)
    # leads
    fig.update_xaxes(title="lead (dias)", tickvals=LEADS)
    # eixo y
    fig.update_yaxes(
        title="MSESS = 1 − MSE / MSE(referência)<br>> 0: melhor que a referência", row=1, col=1
    )
    # títulos
    titulo(
        fig,
        "Quanto cada método melhora sobre a referência?",
        "Teste. 1 = previsão perfeita; 0 = erra tanto quanto a referência. IC 95% por bootstrap pareado.",
    )
    # legenda embaixo
    legenda_embaixo(fig, y=-0.2)
    # tamanho
    fig.update_layout(width=1050, height=520)
    # devolve
    return fig


#: Dias de emissão da figura da regressão móvel: setembro de 2024, em que um dia de
#: queimadas (13/09) entra e sai da janela e muda a reta de um dia para o outro.
DIAS_REGRESSAO = ["2024-09-18", "2024-09-19", "2024-09-20"]

#: Posição do rótulo de cada ponto (dia/mês), para os pontos próximos não se sobreporem.
POSICAO_ROTULO = {
    "12/09": "middle right",
    "13/09": "middle left",
    "14/09": "middle right",
    "15/09": "top left",
    "16/09": "middle left",
    "17/09": "top left",
    "18/09": "bottom right",
    "19/09": "middle right",
}

#: Posição dos rótulos do observado e do calibrado em cada dia de emissão (os dois ficam na
#: mesma vertical e às vezes quase no mesmo ponto).
POSICAO_DIA = {
    "2024-09-18": ("middle right", "middle left"),
    "2024-09-19": ("middle left", "bottom left"),
    "2024-09-20": ("top right", "top left"),
}


def fig_regressao_movel(d: Dados, janela: int = 6) -> go.Figure:
    """A reta da regressão móvel em três dias de emissão seguidos, com dados reais.

    Em cada painel, os pontos são os ``janela`` dias antes da emissão t (x = previsão de
    lead 0 do CAMS, y = média observada), a reta é a de mínimos quadrados nesses pontos e
    a linha vertical é a previsão do CAMS emitida em t para o próprio dia t (lead 0). O
    losango é o valor calibrado (a reta lida nessa previsão) e a estrela, o observado.
    """
    # tabela diária: previsão de lead 0 e observação
    tab = d.diaria[["fc_pm2_5_l0", "obs"]]
    # previsões calibradas do pacote, para conferir a conta da figura
    pkg = d.pred[(d.pred["model"] == "dom_previsao") & (d.pred["lead"] == 0)].set_index(
        "issue_date"
    )["pred"]
    # cor do método
    cor = COR["dom_previsao"]
    # um painel por dia de emissão
    titulos = []
    # dados de cada painel
    paineis = []
    # percorre os dias
    for dia in DIAS_REGRESSAO:
        # data de emissão
        t = pd.Timestamp(dia)
        # os dias t-janela ... t-1
        w = tab.loc[t - pd.Timedelta(days=janela) : t - pd.Timedelta(days=1)].dropna()
        # reta de mínimos quadrados (inclinação, intercepto)
        b, a = np.polyfit(w["fc_pm2_5_l0"], w["obs"], 1)
        # previsão do CAMS emitida em t para t
        x_t = float(tab.loc[t, "fc_pm2_5_l0"])
        # valor calibrado, truncado em zero como no modelo
        y_cal = max(a + b * x_t, 0.0)
        # a conta da figura tem de reproduzir a previsão do pacote
        assert abs(y_cal - float(pkg.loc[t])) < 0.05, (dia, y_cal, pkg.loc[t])
        # guarda o painel
        paineis.append((t, w, a, b, x_t, y_cal, float(tab.loc[t, "obs"])))
        # título do painel: data e equação da reta
        sinal = "+" if a >= 0 else "−"
        titulos.append(
            f"<b>emissão em {t:%d/%m/%Y}</b><br>reta: y = {b:.2f}·x {sinal} {abs(a):.1f}".replace(
                ".", ","
            )
        )
    # figura com três painéis lado a lado, mesmo eixo y
    fig = make_subplots(
        rows=1, cols=3, shared_yaxes=True, subplot_titles=titulos, horizontal_spacing=0.04
    )
    # limite do eixo x comum
    x_max = 50.0
    # percorre os painéis
    for i, (t, w, a, b, x_t, y_cal, y_obs) in enumerate(paineis, start=1):
        # posições dos rótulos do observado e do calibrado
        pos_obs, pos_cal = POSICAO_DIA[f"{t:%Y-%m-%d}"]
        # só a primeira coluna entra na legenda
        leg = i == 1
        # rótulos dia/mês dos pontos
        rot = [f"{x:%d/%m}" for x in w.index]
        # trecho da reta dentro do intervalo dos pontos (ajuste) ...
        x0, x1 = float(w["fc_pm2_5_l0"].min()), float(w["fc_pm2_5_l0"].max())
        # ... desenhado cheio
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[a + b * x0, a + b * x1],
                mode="lines",
                line={"color": cor, "width": 2.5},
                name="reta ajustada nos 6 dias",
                legendgroup="reta",
                showlegend=leg,
                hoverinfo="skip",
            ),
            row=1,
            col=i,
        )
        # extrapolação até a previsão do dia, tracejada
        x_fim = max(x_t, x1)
        fig.add_trace(
            go.Scatter(
                x=[x1, x_fim],
                y=[a + b * x1, a + b * x_fim],
                mode="lines",
                line={"color": cor, "width": 2, "dash": "dot"},
                name="reta fora dos pontos (extrapolação)",
                legendgroup="extra",
                showlegend=leg,
                hoverinfo="skip",
            ),
            row=1,
            col=i,
        )
        # previsão do CAMS do dia: linha vertical
        fig.add_vline(
            x=x_t, line={"color": APAGADO, "width": 1, "dash": "dash"}, row=1, col=i
        )
        # rótulo da linha vertical, no topo do painel
        fig.add_annotation(
            x=x_t,
            y=128,
            text=f"CAMS do dia: {x_t:.1f}".replace(".", ","),
            showarrow=False,
            xanchor="right",
            yanchor="top",
            xshift=-4,
            font={"size": 11, "color": TINTA2},
            row=1,
            col=i,
        )
        # pontos da janela
        fig.add_trace(
            go.Scatter(
                x=w["fc_pm2_5_l0"],
                y=w["obs"],
                mode="markers+text",
                text=rot,
                textposition=[POSICAO_ROTULO.get(r, "top center") for r in rot],
                textfont={"size": 11, "color": TINTA2},
                marker={"size": 11, "color": cor, "line": {"color": FUNDO, "width": 2}},
                name="dias da janela (CAMS × observado)",
                legendgroup="pontos",
                showlegend=leg,
                hovertemplate="%{text}<br>CAMS: %{x:.1f}<br>observado: %{y:.1f}<extra></extra>",
            ),
            row=1,
            col=i,
        )
        # valor observado no dia t
        fig.add_trace(
            go.Scatter(
                x=[x_t],
                y=[y_obs],
                mode="markers+text",
                text=[f"observado {y_obs:.0f}"],
                textposition=pos_obs,
                textfont={"size": 11, "color": TINTA},
                marker={
                    "symbol": "star",
                    "size": 15,
                    "color": TINTA,
                    "line": {"color": FUNDO, "width": 1.5},
                },
                name="observado no dia",
                legendgroup="obs",
                showlegend=leg,
                hovertemplate="observado: %{y:.1f}<extra></extra>",
            ),
            row=1,
            col=i,
        )
        # valor calibrado
        fig.add_trace(
            go.Scatter(
                x=[x_t],
                y=[y_cal],
                mode="markers+text",
                text=[f"calibrado {y_cal:.0f}"],
                textposition=pos_cal,
                textfont={"size": 11, "color": TINTA},
                marker={
                    "symbol": "diamond",
                    "size": 14,
                    "color": cor,
                    "line": {"color": TINTA, "width": 1.5},
                },
                name="previsão calibrada",
                legendgroup="cal",
                showlegend=leg,
                hovertemplate="calibrado: %{y:.1f}<extra></extra>",
            ),
            row=1,
            col=i,
        )
        # eixo x do painel
        fig.update_xaxes(
            range=[0, x_max], title_text="previsão do CAMS, lead 0 (µg/m³)", row=1, col=i
        )
    # eixo y comum
    fig.update_yaxes(range=[0, 130], title_text="MP2,5 observado (µg/m³)", row=1, col=1)
    # títulos
    titulo(
        fig,
        "Como a reta da regressão móvel muda de um dia para o outro?",
        "Média das 5 estações, setembro de 2024. Cada ponto é um dos 6 dias antes da emissão; "
        "a reta é lida na previsão do CAMS do dia (linha tracejada).",
    )
    # legenda abaixo e tamanho
    legenda_embaixo(fig, y=-0.2)
    fig.update_layout(width=1300, height=600, margin={"t": 150, "b": 120})
    # pronto
    return fig


def fig_extremos(d: Dados, lead: int = 1) -> go.Figure:
    """Previsto contra observado (dias acima do P90 em destaque), um painel por método."""
    # previsões do lead
    dl = d.pred[d.pred["lead"] == lead]
    # P90 do treino
    p90 = d.meta["p90"]
    # métodos
    modelos = ["forecast_raw", "dom_previsao", "linear_previsao", "gbm_previsao"]
    # limite comum dos eixos
    lim = float(max(dl["obs"].max(), dl.loc[dl["model"].isin(modelos), "pred"].max())) * 1.05
    # quatro painéis
    fig = make_subplots(
        rows=1,
        cols=4,
        shared_xaxes=True,
        shared_yaxes=True,
        horizontal_spacing=0.025,
        subplot_titles=[ROTULO[m] for m in modelos],
    )
    # percorre métodos
    for j, m in enumerate(modelos, start=1):
        # previsões do método
        s = dl[dl["model"] == m]
        # dias extremos
        e = s[s["obs"] > p90]
        # dias comuns, em cinza
        fig.add_trace(
            go.Scatter(
                x=s["obs"],
                y=s["pred"],
                mode="markers",
                marker={"color": rgba(TINTA2, 0.18), "size": 4},
                name="dias abaixo do P90",
                legendgroup="todos",
                showlegend=j == 1,
                customdata=s["target_date"].dt.strftime(DATA),
                hovertemplate="%{customdata}<br>observado %{x:.1f}, previsto %{y:.1f}<extra></extra>",
            ),
            row=1,
            col=j,
        )
        # dias extremos, na cor do método
        fig.add_trace(
            go.Scatter(
                x=e["obs"],
                y=e["pred"],
                mode="markers",
                marker={
                    "color": COR[m],
                    "size": 8,
                    "symbol": MARCA[m],
                    "line": {"color": "white", "width": 1},
                },
                name=ROTULO[m],
                customdata=e["target_date"].dt.strftime(DATA),
                hovertemplate="%{customdata}<br>observado %{x:.1f}, previsto %{y:.1f}<extra>"
                + ROTULO[m]
                + "</extra>",
            ),
            row=1,
            col=j,
        )
        # linha 1:1
        fig.add_trace(
            go.Scatter(
                x=[0, lim],
                y=[0, lim],
                mode="lines",
                line={"color": APAGADO, "dash": "dash", "width": 1},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=j,
        )
        # P90
        fig.add_vline(x=p90, line={"color": APAGADO, "width": 1, "dash": "dot"}, row=1, col=j)
        # viés nos extremos
        fig.add_annotation(
            x=0.04,
            y=0.97,
            xref=f"x{'' if j == 1 else j} domain",
            yref=f"y{'' if j == 1 else j} domain",
            text=f"viés > P90: {np.mean(e['pred'] - e['obs']):+.1f}".replace(".", ","),
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font={"size": 12, "color": TINTA},
        )
    # eixos iguais
    fig.update_xaxes(range=[0, lim], title="observado (µg/m³)")
    # eixo y
    fig.update_yaxes(range=[0, lim])
    # título do eixo y só no primeiro painel
    fig.update_yaxes(title="previsto (µg/m³)", row=1, col=1)
    # títulos
    titulo(
        fig,
        "Os métodos subestimam os dias extremos?",
        f"Teste, lead {lead}. Coloridos: dias com observado acima do P90 do treino ({p90:.0f} µg/m³, linha pontilhada). Abaixo da diagonal: subestimou.",
    )
    # legenda embaixo
    legenda_embaixo(fig, y=-0.22)
    # tamanho
    fig.update_layout(width=1100, height=430)
    # devolve
    return fig


def fig_diagrama_desempenho(d: Dados, lead: int = 1) -> go.Figure:
    """Diagrama de desempenho (Roebber, 2009): POD contra razão de sucesso (1 − FAR).

    Curvas cinza: CSI constante; retas tracejadas: viés de frequência constante. O canto
    superior direito é a previsão perfeita.
    """
    # limiares
    limiares = d.meta["limiares"]
    # linhas do lead
    cat = d.cat[d.cat["lead"] == lead]
    # número de eventos por limiar
    n_ev = {thr: int(cat.loc[cat["limiar"] == thr, "eventos_obs"].iloc[0]) for thr in limiares}
    # um painel por limiar
    fig = make_subplots(
        rows=1,
        cols=len(limiares),
        shared_yaxes=True,
        horizontal_spacing=0.04,
        subplot_titles=[f"MP2,5 ≥ {thr:g} µg/m³ ({n_ev[thr]} dias com evento)" for thr in limiares],
    )
    # grade para as curvas de CSI
    eixo = np.linspace(0.01, 1, 120)
    # malha
    sr, pod = np.meshgrid(eixo, eixo)
    # CSI em função da razão de sucesso e do POD
    csi = 1 / (1 / sr + 1 / pod - 1)
    # percorre os limiares
    for j, thr in enumerate(limiares, start=1):
        # curvas de CSI constante com rótulos
        fig.add_trace(
            go.Contour(
                x=eixo,
                y=eixo,
                z=csi,
                contours={
                    "start": 0.1,
                    "end": 0.9,
                    "size": 0.2,
                    "coloring": "lines",
                    "showlabels": True,
                    "labelfont": {"size": 10, "color": TINTA2},
                },
                line={"color": EIXO, "width": 1},
                colorscale=[[0, EIXO], [1, EIXO]],
                showscale=False,
                hoverinfo="skip",
            ),
            row=1,
            col=j,
        )
        # retas de viés de frequência constante (POD = viés × SR)
        for vies in [0.5, 1, 2]:
            # reta tracejada a partir da origem
            fig.add_trace(
                go.Scatter(
                    x=[0, min(1, 1 / vies)],
                    y=[0, min(1, vies)],
                    mode="lines",
                    line={"color": APAGADO, "width": 1, "dash": "dash"},
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=j,
            )
            # rótulo na ponta
            fig.add_annotation(
                x=min(1, 1 / vies),
                y=min(1, vies),
                text=f"viés {vies:g}".replace(".", ","),
                showarrow=False,
                xanchor="right",
                yanchor="bottom" if vies < 1 else "top",
                font={"size": 10, "color": TINTA2},
                row=1,
                col=j,
            )
        # linhas deste limiar
        t = cat[cat["limiar"] == thr]
        # métodos que não previram nenhum evento
        sem = []
        # percorre os métodos na ordem fixa
        for m in ORDEM:
            # linha do método
            u = t[t["modelo"] == m]
            # sem linha: pula
            if u.empty:
                continue
            # nenhum evento previsto: não há ponto
            if u[["pod", "far"]].isna().any(axis=None):
                # anota
                sem.append(ROTULO[m])
                continue
            # ponto do método
            fig.add_trace(
                go.Scatter(
                    x=1 - u["far"],
                    y=u["pod"],
                    mode="markers",
                    marker={
                        "color": COR[m],
                        "symbol": MARCA[m],
                        "size": 13,
                        "line": {"color": "white", "width": 1.5},
                    },
                    name=ROTULO[m],
                    legendgroup=m,
                    showlegend=j == 1,
                    customdata=u[["csi", "vies_freq", "eventos_prev", "far"]].values,
                    hovertemplate=f"<b>{ROTULO[m]}</b>"
                    + "<br>POD %{y:.2f}, FAR %{customdata[3]:.2f}<br>CSI %{customdata[0]:.2f}, viés de frequência %{customdata[1]:.2f}<br>%{customdata[2]} dias previstos<extra></extra>",
                ),
                row=1,
                col=j,
            )
        # anota quem nunca previu o evento
        if sem:
            # texto no painel
            fig.add_annotation(
                x=0.98,
                y=0.03,
                text="nunca previram o evento:<br>" + "<br>".join(sem),
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                align="left",
                font={"size": 11, "color": TINTA},
                bgcolor=FUNDO,
                bordercolor=EIXO,
                borderpad=4,
                row=1,
                col=j,
            )
    # eixos do diagrama
    fig.update_xaxes(range=[0, 1.02], title="razão de sucesso (1 − FAR)", showgrid=False, dtick=0.2)
    # eixo y
    fig.update_yaxes(range=[0, 1.02], showgrid=False, dtick=0.2)
    # título do eixo y
    fig.update_yaxes(title="POD (eventos detectados)", row=1, col=1)
    # títulos
    titulo(
        fig,
        "Os métodos acertam os dias acima dos limiares?",
        f"Teste, lead {lead}. Canto superior direito = perfeito; curvas = CSI; retas tracejadas = viés de frequência (< 1: prevê menos eventos que ocorrem).",
    )
    # legenda embaixo
    legenda_embaixo(fig, y=-0.2)
    # tamanho
    fig.update_layout(width=1100, height=480)
    # devolve
    return fig


def fig_serie_teste(d: Dados, lead: int = 1) -> go.Figure:
    """Série diária no teste: observado e todos os métodos (alguns ocultos na legenda)."""
    # previsões do lead
    dl = d.pred[d.pred["lead"] == lead]
    # calendário diário do teste (dias sem amostra viram lacunas)
    dias = pd.date_range(dl["target_date"].min(), dl["target_date"].max(), freq="D")
    # observação, indexada pela data alvo
    obs = dl[dl["model"] == "gbm_previsao"].set_index("target_date")["obs"].reindex(dias)
    # figura
    fig = go.Figure()
    # limiares de referência
    for thr in [25.0, 50.0]:
        # linha horizontal pontilhada
        fig.add_hline(
            y=thr,
            line={"color": APAGADO, "width": 1, "dash": "dot"},
            annotation_text=f"{thr:g} µg/m³",
            annotation_position="top left",
            annotation_font={"size": 10, "color": TINTA2},
        )
    # observação
    fig.add_trace(
        go.Scatter(
            x=obs.index,
            y=obs,
            mode="lines",
            line={"color": TINTA, "width": 2},
            name="observado",
            hovertemplate="observado: %{y:.1f}<extra></extra>",
        )
    )
    # métodos visíveis de saída
    visiveis = {"linear_previsao", "gbm_previsao"}
    # percorre os métodos na ordem fixa
    for m in ORDEM:
        # série do método
        s = dl[dl["model"] == m].set_index("target_date")["pred"].reindex(dias)
        # linha fina
        fig.add_trace(
            go.Scatter(
                x=s.index,
                y=s,
                mode="lines",
                line={"color": COR[m], "width": 1.4},
                name=ROTULO[m],
                visible=True if m in visiveis else "legendonly",
                hovertemplate=f"{ROTULO[m]}: %{{y:.1f}}<extra></extra>",
            )
        )
    # eixo y
    fig.update_yaxes(title="MP2,5 (µg/m³)", rangemode="tozero")
    # seletor de período
    fig.update_xaxes(
        rangeslider={"visible": True, "thickness": 0.07, "bgcolor": FUNDO2},
        hoverformat=DATA,
        tickformat="%m/%Y",
    )
    # títulos
    titulo(
        fig,
        "Onde os métodos erram no período de teste?",
        f"Lead {lead}. Lacunas: dias sem amostra válida. Os demais métodos estão na legenda; arraste a barra de baixo para ver um inverno de perto.",
    )
    # hover com todos os métodos no mesmo dia
    fig.update_layout(hovermode="x unified", width=1100, height=520)
    # devolve
    return fig


#: Figuras na ordem do relatório: (nome do arquivo, função).
FIGURAS: list[tuple[str, Callable[[Dados], go.Figure]]] = [
    # onde estão as estações e a grade do CAMS
    ("01_mapa", fig_mapa),
    # dados ausentes por estação e mês
    ("02_dados_ausentes", fig_ausentes),
    # o viés do CAMS é estável no tempo?
    ("03_serie_mensal", fig_serie_mensal),
    # distribuição e percentis
    ("04_distribuicao", fig_distribuicao),
    # variação por mês e dia da semana
    ("05_boxplots", fig_boxplots),
    # extremos por ano
    ("06_limiares_por_ano", fig_limiares_ano),
    # erro aditivo ou multiplicativo?
    ("07_bland_altman", fig_bland_altman),
    # o viés depende da época?
    ("08_ciclo_sazonal", fig_ciclo_sazonal),
    # variabilidade espacial
    ("09_correlacao_estacoes", fig_correlacao_estacoes),
    # correlação entre variáveis
    ("10_correlacao_variaveis", fig_correlacao_variaveis),
    # memória da série
    ("11_autocorrelacao", fig_autocorrelacao),
    # desempenho por lead
    ("12_erro_por_lead", fig_erro_por_lead),
    # hipótese
    ("13_diferenca_pareada", fig_diferenca_pareada),
    # skill score
    ("14_skill_score", fig_skill),
    # extremos
    ("15_extremos", fig_extremos),
    # limiares
    ("16_diagrama_desempenho", fig_diagrama_desempenho),
    # série do teste
    ("17_serie_teste", fig_serie_teste),
    # a reta da regressão móvel em três dias seguidos (as 18 e 19 vêm do sensibilidade.py)
    ("20_regressao_movel", fig_regressao_movel),
]


def main() -> None:
    """Prepara os dados (se pedido) e gera todas as figuras."""
    # analisador de argumentos
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # config do experimento
    p.add_argument("config", type=Path)
    # pula o preparo (só redesenha a partir dos CSVs)
    p.add_argument("--so-desenhar", action="store_true", help="não refaz os dados nem o bootstrap")
    # gera só as figuras cujo nome contém este texto
    p.add_argument("--so", default="", help="filtro pelo nome da figura")
    # lê a linha de comando
    a = p.parse_args()
    # monta os dados e as tabelas do bootstrap
    if not a.so_desenhar:
        # preparo completo
        preparar(a.config)
    # pasta de resultados (lida da config sem importar o resto)
    from pm25bench import load_config

    # dados das figuras
    d = carregar(Path(load_config(a.config).output_dir))
    # pasta das figuras
    SAIDA.mkdir(exist_ok=True)
    # percorre as figuras
    for nome, funcao in FIGURAS:
        # filtro opcional
        if a.so in nome:
            # gera e grava
            salvar(funcao(d), SAIDA, nome)


# executa só quando chamado como script
if __name__ == "__main__":
    main()
