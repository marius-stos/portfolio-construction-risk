"""Interactive Dash dashboard for the portfolio_risk library.

Run::

    python dashboard/app.py

Then open http://127.0.0.1:8010. Pick the construction methods, rebalance
frequency, covariance estimator and transaction-cost level, and the app reruns
the walk-forward backtest live and shows equity, drawdown, a metrics table, the
latest allocation and its risk decomposition.
"""
from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, dash_table
from dash.dependencies import Input, Output

from portfolio_risk import backtest, covariance, data, metrics, risk

OUTPUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
CACHE = os.path.join(OUTPUT, "prices.csv")

# ---- load data once -------------------------------------------------------- #
os.makedirs(OUTPUT, exist_ok=True)
PRICES = data.download_prices(list(data.DEFAULT_UNIVERSE), start="2008-01-01", cache=CACHE)
RETS = data.to_returns(PRICES)
SECTORS = data.DEFAULT_UNIVERSE

METHOD_LABELS = {
    "equal_weight": "Equal weight (1/N)",
    "inverse_vol": "Inverse volatility",
    "min_variance": "Minimum variance",
    "risk_parity": "Risk parity (ERC)",
    "hrp": "Hierarchical Risk Parity",
    "max_sharpe": "Max Sharpe (tangency)",
    "mean_variance": "Mean-variance",
    "black_litterman": "Black-Litterman",
}

app = Dash(__name__)
app.title = "Portfolio Construction & Risk Lab"

CARD = {"backgroundColor": "#ffffff", "borderRadius": "10px",
        "padding": "16px", "boxShadow": "0 1px 4px rgba(0,0,0,0.08)", "marginBottom": "16px"}

app.layout = html.Div(
    style={"maxWidth": "1200px", "margin": "0 auto", "fontFamily": "Inter, system-ui, sans-serif",
           "backgroundColor": "#f4f5f7", "padding": "24px"},
    children=[
        html.H2("Portfolio Construction & Risk Lab"),
        html.P("Walk-forward comparison of allocation methods on a cross-asset ETF universe. "
               "Estimation uses trailing data only — results are net of transaction costs.",
               style={"color": "#555"}),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr 1fr", "gap": "16px", **CARD}, children=[
            html.Div([
                html.Label("Methods", style={"fontWeight": 600}),
                dcc.Dropdown(
                    id="methods",
                    options=[{"label": v, "value": k} for k, v in METHOD_LABELS.items()],
                    value=["equal_weight", "risk_parity", "hrp", "min_variance", "max_sharpe"],
                    multi=True,
                ),
            ]),
            html.Div([
                html.Label("Rebalance", style={"fontWeight": 600}),
                dcc.Dropdown(id="rebalance",
                             options=[{"label": l, "value": v} for l, v in
                                      [("Weekly", "W"), ("Monthly", "M"), ("Quarterly", "Q")]],
                             value="M", clearable=False),
            ]),
            html.Div([
                html.Label("Covariance", style={"fontWeight": 600}),
                dcc.Dropdown(id="cov",
                             options=[{"label": l, "value": v} for l, v in
                                      [("Ledoit-Wolf", "ledoit_wolf"), ("Sample", "sample"),
                                       ("EWMA", "ewma"), ("Denoised (RMT)", "denoised")]],
                             value="ledoit_wolf", clearable=False),
            ]),
            html.Div([
                html.Label("Cost (bps)", style={"fontWeight": 600}),
                dcc.Slider(id="cost", min=0, max=30, step=5, value=10,
                           marks={i: str(i) for i in range(0, 31, 10)}),
                html.Br(),
                html.Label("Lookback (days)", style={"fontWeight": 600}),
                dcc.Slider(id="lookback", min=126, max=504, step=63, value=252,
                           marks={126: "126", 252: "252", 504: "504"}),
            ]),
        ]),
        dcc.Loading(html.Div([
            html.Div(dcc.Graph(id="equity"), style=CARD),
            html.Div(dcc.Graph(id="drawdown"), style=CARD),
            html.Div([html.H4("Performance (net of costs)"),
                      dash_table.DataTable(
                          id="table",
                          style_cell={"fontFamily": "monospace", "fontSize": "13px", "padding": "6px"},
                          style_header={"fontWeight": "bold", "backgroundColor": "#eef0f3"},
                          sort_action="native")], style=CARD),
            html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"}, children=[
                html.Div(dcc.Graph(id="weights"), style=CARD),
                html.Div(dcc.Graph(id="riskcontrib"), style=CARD),
            ]),
        ])),
        html.P("portfolio_risk — github.com/marius-stos", style={"textAlign": "center", "color": "#999"}),
    ],
)


def _run(methods, rebalance, cov, cost, lookback):
    return backtest.run_many(
        RETS, methods, lookback=lookback, rebalance=rebalance,
        cov_method=cov, cost_bps=cost,
    )


@app.callback(
    Output("equity", "figure"), Output("drawdown", "figure"),
    Output("table", "data"), Output("table", "columns"),
    Output("weights", "figure"), Output("riskcontrib", "figure"),
    Input("methods", "value"), Input("rebalance", "value"),
    Input("cov", "value"), Input("cost", "value"), Input("lookback", "value"),
)
def update(methods, rebalance, cov, cost, lookback):
    if not methods:
        methods = ["equal_weight"]
    results = _run(methods, rebalance, cov, float(cost), int(lookback))

    # equity
    eq_fig = go.Figure()
    for name, res in results.items():
        eq_fig.add_trace(go.Scatter(x=res.equity.index, y=res.equity.values,
                                    name=METHOD_LABELS.get(name, name), mode="lines"))
    eq_fig.update_layout(title="Growth of $1 (log scale)", yaxis_type="log",
                         template="plotly_white", height=420, legend_orientation="h")

    # drawdown
    dd_fig = go.Figure()
    for name, res in results.items():
        dd = risk.drawdown_series(res.returns)
        dd_fig.add_trace(go.Scatter(x=dd.index, y=dd.values * 100,
                                    name=METHOD_LABELS.get(name, name), mode="lines"))
    dd_fig.update_layout(title="Drawdown (%)", template="plotly_white",
                         height=320, legend_orientation="h")

    # table
    tbl = metrics.summary_table({n: r.returns for n, r in results.items()})
    tbl["avg_turnover"] = pd.Series({n: r.avg_turnover for n, r in results.items()})
    tbl = tbl.sort_values("sharpe", ascending=False).round(3)
    tbl.insert(0, "method", [METHOD_LABELS.get(i, i) for i in tbl.index])
    columns = [{"name": c.replace("_", " ").title(), "id": c} for c in tbl.columns]
    data_rows = tbl.to_dict("records")

    # latest weights of the best (top-Sharpe) method
    best = tbl.index[0]
    best_res = results[best]
    w_fig = go.Figure()
    if not best_res.weights.empty:
        wdf = best_res.weights.rename(columns=SECTORS)
        for col in wdf.columns:
            w_fig.add_trace(go.Scatter(x=wdf.index, y=wdf[col], name=col,
                                       mode="lines", stackgroup="one"))
    w_fig.update_layout(title=f"Weights over time — {METHOD_LABELS.get(best, best)}",
                        template="plotly_white", height=380, legend_orientation="h")

    # risk contributions of latest allocation
    rc_fig = go.Figure()
    if not best_res.weights.empty:
        last_cov = covariance.estimate(cov, RETS.iloc[-int(lookback):])
        rc = risk.risk_contributions(best_res.weights.iloc[-1], last_cov)
        rc = rc.rename(index=SECTORS).sort_values("pct_rc")
        rc_fig.add_trace(go.Bar(x=rc["pct_rc"].values * 100, y=rc.index, orientation="h",
                                marker_color="#4c72b0", name="risk"))
        rc_fig.add_trace(go.Bar(x=rc["weight"].values * 100, y=rc.index, orientation="h",
                                marker_color="#dd8452", name="weight", opacity=0.6))
    rc_fig.update_layout(title=f"Weight vs risk share (%) — {METHOD_LABELS.get(best, best)}",
                         template="plotly_white", height=380, barmode="group",
                         legend_orientation="h")

    return eq_fig, dd_fig, data_rows, columns, w_fig, rc_fig


if __name__ == "__main__":
    app.run(debug=False, port=8010)
