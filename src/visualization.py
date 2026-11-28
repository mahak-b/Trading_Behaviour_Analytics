"""Small Plotly charts that share visual conventions and units."""
import plotly.graph_objects as go

TEAL = "#17665F"
BLUE = "#55738D"
RED = "#AD523F"
INK = "#213638"


def style(fig, y_title="", height=285):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=12, t=10, b=8),
                      font=dict(family="Arial, sans-serif", size=12, color=INK),
                      hovermode="closest", bargap=0.18, showlegend=False)
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(title=y_title, gridcolor="#E4EAE8", zerolinecolor="#BBC8C4")
    return fig


def series_chart(values, unit, kind="line", color=TEAL):
    if kind == "bars":
        colors = [RED if v < 0 else color for v in values]
        trace = go.Bar(x=values.index, y=values, marker_color=colors)
    else:
        trace = go.Scatter(x=values.index, y=values, mode="lines", line=dict(color=color, width=2.2))
    return style(go.Figure(trace), unit)


def frequency_chart(days):
    fig = series_chart(days.trades, "Closed trades", "bars", BLUE)
    fig.data[0].name = "Actual closes"
    fig.add_scatter(x=days.index, y=days.prior_median_count, name="Prior median", mode="lines",
                    line=dict(color=INK, width=2))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.18))
    return fig


def holding_chart(trades):
    return style(go.Figure(go.Histogram(x=trades.hold_minutes, nbinsx=30, marker_color=BLUE)),
                 "Number of trades").update_xaxes(title="Elapsed minutes")


def sector_chart(shares):
    fig = go.Figure(go.Bar(x=shares.values, y=shares.index, orientation="h", marker_color=TEAL))
    return style(fig).update_xaxes(title="Share of entry value (%)", range=[0, 100])


def anomaly_chart(scored):
    fig = series_chart(scored.anomaly_score, "Anomaly score", color=BLUE)
    flagged = scored[scored.forest_flag]
    fig.add_scatter(x=flagged.index, y=flagged.anomaly_score, mode="markers", name="Flagged",
                    marker=dict(color=RED, size=9, symbol="diamond"))
    fig.add_hline(y=0, line_dash="dot", line_color=INK)
    return fig
