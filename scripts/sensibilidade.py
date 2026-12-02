"""Sensibilidade e ablação: janela da regressão móvel e variáveis da regressão e do LightGBM.

Duas análises, ambas com IC 95% por bootstrap pareado em blocos (os mesmos parâmetros do
benchmark), só com a previsão do CAMS como entrada:

1. **Janela** (``configs/benchmark_media_sp5_janela.yaml``): regressão móvel com 6 e com
   14 dias de ajuste, nos mesmos dias; e a de 14 dias contra a regressão linear e o LightGBM
   da rodada principal, restritos a esses mesmos dias. Figura ``18_janela``.
2. **Ablação** (``configs/benchmark_media_sp5_ablacao.yaml``): para a regressão linear e o
   LightGBM, ``métrica(sem o grupo) − métrica(completo)`` por grupo de variáveis e lead.
   Diferença positiva: o modelo piora sem o grupo, ou seja, o grupo ajuda. Figura
   ``19_ablacao``.

Uso (da raiz do repositório, depois das três rodadas: principal, janela e ablação)::

    ../Benchmark/.venv/bin/python scripts/sensibilidade.py

Saídas: ``results_media_sp5_ablacao/ablacao.csv``, ``results_media_sp5_janela/janela.csv``
e ``figuras/18_janela.png``, ``figuras/19_ablacao.png`` (+ ``figuras/html/``).
"""

from __future__ import annotations

# Path: caminhos
from pathlib import Path

# numpy: vetores
import numpy as np

# pandas: tabelas
import pandas as pd

# plotly: figura interativa
import plotly.graph_objects as go

# identidade visual comum às figuras
from estilo import COR, FUNDO, MARCA, ROTULO, TINTA2, legenda_embaixo, salvar, titulo

# painéis lado a lado
from plotly.subplots import make_subplots

# config do benchmark
from pm25bench import load_config

# métricas de erro
from pm25bench.metrics import mae, rmse

# diferença pareada por lead com IC
from pm25bench_calibracao.avaliacao import tabela_diferencas

# grupos de variáveis da ablação
from pm25bench_calibracao.features import GRUPOS_PREVISAO

#: Raiz do repositório (pasta acima de scripts/).
RAIZ = Path(__file__).resolve().parent.parent

#: Pasta das figuras.
SAIDA = RAIZ / "figuras"

#: Modelos completos que passam pela ablação.
MODELOS = ["linear_previsao", "gbm_previsao"]

#: Texto de cada grupo retirado, na ordem dos painéis.
TEXTO_GRUPO: dict[str, str] = {
    # previsão do CAMS para o dia alvo
    "cams": "sem a previsão do CAMS",
    # erro recente da previsão
    "erro": "sem o erro recente do CAMS",
    # observação de ontem
    "ontem": "sem a obs. de ontem",
    # média das observações da semana
    "media": "sem a média da semana",
    # seno e cosseno do dia do ano
    "sazonal": "sem a sazonalidade",
}


def tabela(pred: pd.DataFrame, block_days: int, n_boot: int, seed: int) -> pd.DataFrame:
    """Diferença (sem o grupo − completo) de MAE e RMSE por modelo, grupo e lead."""
    # partes da tabela final
    partes = []
    # percorre os dois modelos
    for modelo in MODELOS:
        # nomes das variantes sem cada grupo
        variantes = [f"{modelo}_sem_{g}" for g in GRUPOS_PREVISAO]
        # percorre as duas métricas
        for nome_metrica, metrica in [("MAE", mae), ("RMSE", rmse)]:
            # diferença pareada contra o modelo completo, por lead
            t = tabela_diferencas(
                pred, modelo, variantes, metrica, block_days=block_days, n_boot=n_boot, seed=seed
            )
            # grupo retirado, a partir do sufixo do nome
            t["grupo"] = t["modelo"].str.rsplit("_sem_", n=1).str[1]
            # modelo completo de referência
            t["modelo"] = modelo
            # métrica usada
            t["metrica"] = nome_metrica
            # guarda
            partes.append(t)
    # junta tudo, com as colunas numa ordem legível
    return pd.concat(partes)[
        ["modelo", "grupo", "metrica", "lead", "n", "dif", "ic_lo", "ic_hi", "significativa"]
    ]


def figura(t: pd.DataFrame, block_days: int, n_boot: int) -> go.Figure:
    """RMSE(sem o grupo) − RMSE(completo) por lead, um painel por grupo retirado."""
    # só o RMSE na figura (o MAE fica na tabela)
    t = t[t["metrica"] == "RMSE"]
    # grupos na ordem dos painéis
    grupos = list(TEXTO_GRUPO)
    # um painel por grupo, mesmo eixo y
    fig = make_subplots(
        rows=1,
        cols=len(grupos),
        shared_yaxes=True,
        horizontal_spacing=0.025,
        subplot_titles=[TEXTO_GRUPO[g] for g in grupos],
    )
    # percorre os painéis
    for j, g in enumerate(grupos, start=1):
        # os dois modelos, levemente deslocados no x para não se sobreporem
        for modelo, desl in [("linear_previsao", -0.12), ("gbm_previsao", 0.12)]:
            # linhas deste modelo e grupo
            s = t[(t["modelo"] == modelo) & (t["grupo"] == g)].sort_values("lead")
            # texto de significância para o hover
            sig = np.where(s["significativa"], "significativa", "não significativa (IC contém 0)")
            # ponto e IC na cor do modelo
            fig.add_trace(
                go.Scatter(
                    x=s["lead"] + desl,
                    y=s["dif"],
                    mode="markers",
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": s["ic_hi"] - s["dif"],
                        "arrayminus": s["dif"] - s["ic_lo"],
                        "color": COR[modelo],
                        "thickness": 2,
                        "width": 4,
                    },
                    marker={
                        # cheio se significativa, vazado se não
                        "color": [COR[modelo] if v else FUNDO for v in s["significativa"]],
                        "size": 10,
                        "symbol": MARCA[modelo],
                        "line": {"color": COR[modelo], "width": 2},
                    },
                    name=ROTULO[modelo],
                    legendgroup=modelo,
                    # legenda só no primeiro painel
                    showlegend=j == 1,
                    customdata=np.column_stack([s["ic_lo"], s["ic_hi"], sig]),
                    hovertemplate=f"{ROTULO[modelo]} {TEXTO_GRUPO[g]}<br>lead %{{x:.0f}}: %{{y:+.2f}} µg/m³<br>IC 95%: [%{{customdata[0]:.2f}}; %{{customdata[1]:.2f}}]<br>%{{customdata[2]}}<extra></extra>",
                ),
                row=1,
                col=j,
            )
        # referência em zero
        fig.add_hline(y=0, line={"color": TINTA2, "width": 1.2}, row=1, col=j)
    # leads no eixo x
    fig.update_xaxes(title="lead (dias)", tickvals=[0, 1, 2, 3], range=[-0.5, 3.5])
    # eixo y do primeiro painel
    fig.update_yaxes(title="aumento do RMSE (µg/m³)<br>> 0: o grupo ajuda", row=1, col=1)
    # títulos
    titulo(
        fig,
        "Quais variáveis fazem diferença?",
        f"Teste. RMSE sem o grupo menos RMSE do modelo completo, IC 95% por bootstrap pareado em blocos de {block_days} dias ({n_boot} reamostras). Marcador cheio: significativa.",
    )
    # legenda embaixo
    legenda_embaixo(fig, y=-0.2)
    # tamanho
    fig.update_layout(width=1250, height=480)
    # devolve
    return fig


#: Comparações do teste de janela: (A, B, título do painel). Diferença = métrica(A) − métrica(B).
COMPARACOES_JANELA: list[tuple[str, str, str]] = [
    # efeito da janela, nos mesmos dias
    ("dom_previsao_14d", "dom_previsao_6d", "regressão móvel: 14 − 6 dias"),
    # janela longa contra a regressão linear
    ("dom_previsao_14d", "linear_previsao", "regressão móvel 14 d − regressão linear"),
    # janela longa contra o LightGBM
    ("dom_previsao_14d", "gbm_previsao", "regressão móvel 14 d − LightGBM"),
]


def tabela_janela(
    pred_janela: pd.DataFrame,
    pred_principal: pd.DataFrame,
    block_days: int,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Diferenças de MAE e RMSE das comparações de ``COMPARACOES_JANELA``, por lead.

    A rodada de janela tem menos dias (o contexto de 15 dias descarta mais amostras); a
    regressão linear e o LightGBM da rodada principal são restritos a esses mesmos dias,
    para o bootstrap parear exatamente as mesmas amostras.
    """
    # dias de emissão presentes na rodada de janela
    dias = set(pred_janela["issue_date"])
    # regressão linear e LightGBM da rodada principal, só nesses dias
    extra = pred_principal[
        pred_principal["model"].isin(["linear_previsao", "gbm_previsao"])
        & pred_principal["issue_date"].isin(dias)
    ]
    # todas as previsões juntas
    pred = pd.concat([pred_janela, extra])
    # partes da tabela
    partes = []
    # percorre as comparações
    for a, b, rotulo in COMPARACOES_JANELA:
        # percorre as duas métricas
        for nome_metrica, metrica in [("MAE", mae), ("RMSE", rmse)]:
            # diferença pareada de A contra B, por lead
            t = tabela_diferencas(
                pred, b, [a], metrica, block_days=block_days, n_boot=n_boot, seed=seed
            )
            # identifica a comparação e a métrica
            t["comparacao"], t["referencia"], t["metrica"] = rotulo, b, nome_metrica
            # guarda
            partes.append(t)
    # junta tudo, com as colunas numa ordem legível
    return pd.concat(partes)[
        [
            "comparacao",
            "modelo",
            "referencia",
            "metrica",
            "lead",
            "n",
            "dif",
            "ic_lo",
            "ic_hi",
            "significativa",
        ]
    ]


def figura_janela(t: pd.DataFrame, block_days: int, n_boot: int) -> go.Figure:
    """Diferenças de RMSE do teste de janela, um painel por comparação."""
    # só o RMSE na figura (o MAE fica na tabela)
    t = t[t["metrica"] == "RMSE"]
    # um painel por comparação, mesmo eixo y
    fig = make_subplots(
        rows=1,
        cols=len(COMPARACOES_JANELA),
        shared_yaxes=True,
        horizontal_spacing=0.04,
        subplot_titles=[c[2] for c in COMPARACOES_JANELA],
    )
    # cor e marcador da regressão móvel (o método testado)
    cor, marca = COR["dom_previsao"], MARCA["dom_previsao"]
    # percorre os painéis
    for j, (_, _, rotulo) in enumerate(COMPARACOES_JANELA, start=1):
        # linhas desta comparação
        s = t[t["comparacao"] == rotulo].sort_values("lead")
        # texto de significância para o hover
        sig = np.where(s["significativa"], "significativa", "não significativa (IC contém 0)")
        # ponto e IC
        fig.add_trace(
            go.Scatter(
                x=s["lead"],
                y=s["dif"],
                mode="markers",
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": s["ic_hi"] - s["dif"],
                    "arrayminus": s["dif"] - s["ic_lo"],
                    "color": cor,
                    "thickness": 2,
                    "width": 5,
                },
                marker={
                    # cheio se significativa, vazado se não
                    "color": [cor if v else FUNDO for v in s["significativa"]],
                    "size": 11,
                    "symbol": marca,
                    "line": {"color": cor, "width": 2},
                },
                showlegend=False,
                customdata=np.column_stack([s["ic_lo"], s["ic_hi"], sig, s["n"]]),
                hovertemplate=f"{rotulo}<br>lead %{{x:.0f}}: %{{y:+.2f}} µg/m³<br>IC 95%: [%{{customdata[0]:.2f}}; %{{customdata[1]:.2f}}]<br>%{{customdata[2]}}, n = %{{customdata[3]}}<extra></extra>",
            ),
            row=1,
            col=j,
        )
        # referência em zero
        fig.add_hline(y=0, line={"color": TINTA2, "width": 1.2}, row=1, col=j)
    # leads no eixo x
    fig.update_xaxes(title="lead (dias)", tickvals=[0, 1, 2, 3], range=[-0.5, 3.5])
    # eixo y do primeiro painel
    fig.update_yaxes(
        title="diferença de RMSE (µg/m³)<br>< 0: regressão móvel de 14 dias erra menos",
        row=1,
        col=1,
    )
    # número de dias comparados
    n = int(t["n"].iloc[0])
    # títulos
    titulo(
        fig,
        "A janela de 14 dias, como no SISAM, melhora a regressão móvel?",
        f"Teste, {n} dias com 14 dias de contexto completos. IC 95% por bootstrap pareado em blocos de {block_days} dias ({n_boot} reamostras). Marcador cheio: significativa.",
    )
    # tamanho
    fig.update_layout(width=1050, height=460, margin={"b": 70})
    # devolve
    return fig


def _parametros() -> tuple[int, int]:
    """Blocos e reamostras do bootstrap, lidos da config da ablação (iguais nas três)."""
    # config da ablação
    cfg = load_config(RAIZ / "configs" / "benchmark_media_sp5_ablacao.yaml")
    # tamanho dos blocos e número de reamostras
    return cfg.block_days, cfg.n_boot


def fig_janela() -> go.Figure:
    """Figura 18 a partir de ``janela.csv`` já gravado (para o notebook)."""
    # tabela gravada por main()
    t = pd.read_csv(RAIZ / "results_media_sp5_janela" / "janela.csv")
    # figura com os parâmetros do bootstrap
    return figura_janela(t, *_parametros())


def fig_ablacao() -> go.Figure:
    """Figura 19 a partir de ``ablacao.csv`` já gravado (para o notebook)."""
    # tabela gravada por main()
    t = pd.read_csv(RAIZ / "results_media_sp5_ablacao" / "ablacao.csv")
    # figura com os parâmetros do bootstrap
    return figura(t, *_parametros())


def main() -> None:
    """Calcula as tabelas de janela e de ablação e desenha as figuras 18 (janela) e 19 (ablação)."""
    # configs das três rodadas
    cfg_pri, cfg_jan, cfg_abl = (
        load_config(RAIZ / "configs" / f"benchmark_media_sp5_{n}.yaml")
        for n in ("previsao", "janela", "ablacao")
    )
    # parâmetros do bootstrap (iguais nas três configs)
    args = (cfg_abl.block_days, cfg_abl.n_boot, cfg_abl.seed)
    # pasta das figuras
    SAIDA.mkdir(exist_ok=True)
    # ---- ablação
    res = RAIZ / cfg_abl.output_dir
    # tabela com o bootstrap
    t = tabela(pd.read_csv(res / "predictions.csv"), *args)
    # grava
    t.round(3).to_csv(res / "ablacao.csv", index=False)
    # registro
    print(f"{res.name}/ablacao.csv")
    # figura
    salvar(figura(t, *args[:2]), SAIDA, "19_ablacao")
    # ---- janela
    res = RAIZ / cfg_jan.output_dir
    # previsões da rodada de janela e da principal
    pj = pd.read_csv(res / "predictions.csv")
    # rodada principal
    pp = pd.read_csv(RAIZ / cfg_pri.output_dir / "predictions.csv")
    # tabela com o bootstrap
    t = tabela_janela(pj, pp, *args)
    # grava
    t.round(3).to_csv(res / "janela.csv", index=False)
    # registro
    print(f"{res.name}/janela.csv")
    # figura
    salvar(figura_janela(t, *args[:2]), SAIDA, "18_janela")


# executa só quando chamado como script
if __name__ == "__main__":
    main()
