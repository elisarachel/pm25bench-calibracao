"""Identidade visual comum a todas as figuras: paleta, fonte e tema do plotly.

Cada método tem sempre a mesma cor e o mesmo marcador, em todas as figuras. A paleta
categórica foi validada (``validate_palette.js`` da skill de visualização) contra o fundo
``FUNDO``: banda de luminosidade, croma mínimo, separação para daltonismo (protan/deutan,
ΔE ≥ 8 entre vizinhas na ordem ``ORDEM``) e separação para visão normal (ΔE ≥ 15). Várias
cores ficam abaixo de 3:1 de contraste com o fundo, então toda figura traz legenda ou
rótulo direto, e o notebook traz a tabela com os números.
"""

from __future__ import annotations

# Path: caminhos
from pathlib import Path

# plotly: figuras interativas
import plotly.graph_objects as go

# registro de temas do plotly
import plotly.io as pio

# ---------------------------------------------------------------- fonte e tintas

#: Fonte arredondada (Nunito, OFL), com alternativas do sistema.
FONTE = "Nunito, 'Segoe UI', system-ui, sans-serif"

#: Fundo das figuras (creme bem claro).
FUNDO = "#fffcf8"

#: Fundo secundário (faixas de período, polígono do município).
FUNDO2 = "#f5eff2"

#: Tinta principal: textos e a observação (a "verdade" é sempre desenhada em tinta).
TINTA = "#3b3550"

#: Tinta secundária: rótulos de eixo e anotações.
TINTA2 = "#6e6880"

#: Tinta apagada: ticks e linhas de referência.
APAGADO = "#a39dae"

#: Linhas de grade.
GRADE = "#efe8ec"

#: Eixos e linhas de base.
EIXO = "#d8cfd6"

# ---------------------------------------------------------------- métodos

#: Ordem fixa dos métodos (a ordem da paleta validada; não reordenar).
ORDEM: list[str] = [
    # LightGBM
    "gbm_previsao",
    # previsão do CAMS sem correção
    "forecast_raw",
    # climatologia
    "climatology",
    # correção linear local
    "dom_previsao",
    # regressão linear
    "linear_previsao",
    # persistência
    "persistence",
]

#: Cor de cada método.
COR: dict[str, str] = {
    # lavanda
    "gbm_previsao": "#7b6fde",
    # coral
    "forecast_raw": "#f0785a",
    # verde menta
    "climatology": "#3faf82",
    # mel
    "dom_previsao": "#e0a12a",
    # azul céu
    "linear_previsao": "#3f9be0",
    # rosa
    "persistence": "#e06fa0",
}

#: Marcador de cada método (codificação além da cor).
MARCA: dict[str, str] = {
    # losango
    "gbm_previsao": "diamond",
    # quadrado
    "forecast_raw": "square",
    # cruz
    "climatology": "cross",
    # triângulo para cima
    "dom_previsao": "triangle-up",
    # círculo
    "linear_previsao": "circle",
    # triângulo para baixo
    "persistence": "triangle-down",
}

#: Nome de cada método nas figuras.
ROTULO: dict[str, str] = {
    # nomes curtos em português
    "gbm_previsao": "LightGBM",
    "forecast_raw": "CAMS bruto",
    "climatology": "climatologia",
    # reta reajustada todo dia nos 6 dias anteriores (adaptada do DOM de Monteiro et al., 2013)
    "dom_previsao": "regressão móvel",
    "linear_previsao": "regressão linear",
    "persistence": "persistência",
}

#: Coral claro: CAMS antes da troca de versão de 25/01/2017.
CAMS_ANTES = "#f5ac98"

#: Coral escuro: CAMS a partir da troca de versão.
CAMS_DEPOIS = "#d4573a"

#: Escala sequencial (magnitude): lavanda, do quase-fundo ao escuro.
SEQUENCIAL: list[list[float | str]] = [
    # zero: quase o fundo
    [0.0, "#f6f3fd"],
    # passos intermediários
    [0.25, "#d6d0f6"],
    [0.5, "#a99eec"],
    [0.75, "#7b6fde"],
    # máximo: lavanda escura
    [1.0, "#3f3592"],
]

#: Escala sequencial para marcadores: começa num tom médio, para o menor valor não sumir
#: no fundo.
SEQUENCIAL_MARCA: list[list[float | str]] = [
    # menor valor: lavanda clara, ainda visível no fundo
    [0.0, "#c3bbf2"],
    # meio
    [0.5, "#7b6fde"],
    # maior valor: lavanda escura
    [1.0, "#2f2775"],
]

#: Escala divergente (correlação): azul céu ↔ cinza neutro ↔ coral.
DIVERGENTE: list[list[float | str]] = [
    # -1: azul
    [0.0, "#1f6fb0"],
    [0.25, "#8cc3ee"],
    # 0: cinza neutro (sem matiz no meio)
    [0.5, "#f2eeec"],
    [0.75, "#f6ab95"],
    # +1: coral escuro
    [1.0, "#b8432a"],
]


def rgba(hexa: str, alfa: float) -> str:
    """Converte ``#rrggbb`` em ``rgba(r, g, b, alfa)`` (preenchimentos translúcidos)."""
    # componentes vermelho, verde e azul
    r, g, b = (int(hexa[i : i + 2], 16) for i in (1, 3, 5))
    # texto no formato do plotly
    return f"rgba({r},{g},{b},{alfa})"


# ---------------------------------------------------------------- tema

#: Eixo padrão: grade clara, linha de eixo discreta, ticks em tinta secundária.
_EIXO = {
    # grade
    "gridcolor": GRADE,
    # linha do eixo
    "showline": True,
    "linecolor": EIXO,
    # linha do zero (só no eixo y; no x ela vira uma vertical sem sentido)
    "zerolinecolor": EIXO,
    "zeroline": False,
    # marcas para fora
    "ticks": "outside",
    "tickcolor": EIXO,
    "ticklen": 4,
    # textos dos ticks
    "tickfont": {"color": TINTA2, "size": 12},
    # título do eixo
    "title": {"font": {"color": TINTA2, "size": 13}, "standoff": 8},
}

# registra o tema "fofo"
pio.templates["fofo"] = go.layout.Template(
    layout={
        # fonte de tudo
        "font": {"family": FONTE, "size": 13, "color": TINTA},
        # fundos
        "paper_bgcolor": FUNDO,
        "plot_bgcolor": FUNDO,
        # título à esquerda, em negrito
        "title": {
            "x": 0.01,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "font": {"size": 19, "color": TINTA, "weight": 700},
            "subtitle": {"font": {"size": 13, "color": TINTA2}},
        },
        # eixos
        "xaxis": _EIXO,
        "yaxis": {**_EIXO, "zeroline": True},
        # legenda horizontal acima da área de dados
        "legend": {
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": 1.0,
            "yanchor": "bottom",
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 12, "color": TINTA},
        },
        # caixa do hover
        "hoverlabel": {
            "bgcolor": "white",
            "bordercolor": EIXO,
            "font": {"family": FONTE, "size": 12, "color": TINTA},
        },
        # cores na ordem da paleta (só para traços sem cor explícita)
        "colorway": [COR[m] for m in ORDEM],
        # margens com espaço para título, subtítulo e legenda
        "margin": {"l": 70, "r": 30, "t": 120, "b": 60},
        # títulos de subgráficos (anotações) em tinta secundária
        "annotationdefaults": {"font": {"size": 12, "color": TINTA2}},
        # barras com cantos arredondados
        "barcornerradius": 4,
        # números no padrão brasileiro: vírgula decimal, ponto de milhar
        "separators": ",.",
    }
)

# tema padrão de todas as figuras criadas depois deste import
pio.templates.default = "fofo"


def titulo(fig: go.Figure, pergunta: str, detalhe: str) -> None:
    """Título (a pergunta que a figura responde) e subtítulo (o que está desenhado)."""
    # aplica os dois textos
    fig.update_layout(title={"text": pergunta, "subtitle": {"text": detalhe}})


def legenda_embaixo(fig: go.Figure, y: float = -0.16) -> None:
    """Legenda horizontal abaixo dos gráficos (quando há títulos de subgráficos em cima)."""
    # posição abaixo da área de dados
    fig.update_layout(legend={"y": y, "yanchor": "top", "x": 0.5, "xanchor": "center"})


def salvar(fig: go.Figure, pasta: Path, nome: str) -> None:
    """Grava ``<pasta>/<nome>.png`` (para o LaTeX) e ``<pasta>/html/<nome>.html`` (interativo).

    O tamanho é o definido na própria figura (``layout.width`` e ``layout.height``).
    """
    # imagem em alta resolução, no tamanho da figura
    fig.write_image(pasta / f"{nome}.png", scale=2)
    # pasta das páginas interativas
    (pasta / "html").mkdir(exist_ok=True)
    # página interativa (plotly.js pelo CDN, arquivo pequeno)
    fig.write_html(pasta / "html" / f"{nome}.html", include_plotlyjs="cdn")
    # registro
    print(f"{pasta.name}/{nome}.png")
