"""Generate monitoring/grafana/dashboards/churn-api.json (Power BI-style production dashboard).

Run: python scripts/build_dashboard.py  (stdlib only; Grafana provisions the committed JSON)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "monitoring/grafana/dashboards/churn-api.json"
DS = {"type": "prometheus", "uid": "prometheus"}

# Power BI default theme colours + semantic good / neutral / bad.
BLUE, NAVY, ORANGE, PURPLE = "#118DFF", "#12239E", "#E66C37", "#6B007B"
MAGENTA, VIOLET, GOLD, GREY = "#E044A7", "#744EC2", "#D9B300", "#8A8886"
GOOD, WARN, BAD = "#1AAB40", "#D9B300", "#D64554"

JOB = 'job="churn-api"'
MV = 'model_version=~"$model_version"'
SCORED = f'route=~"/predict|/explain",{JOB}'
ERR_PCT = (
    f'(sum(rate(http_requests_total{{{SCORED},status=~"5.."}}[1m])) or vector(0)) / '
    f"clamp_min(sum(rate(http_requests_total{{{SCORED}}}[1m])), 0.001) * 100"
)

_ids = iter(range(1, 1000))


def target(expr, legend="", instant=False, fmt="time_series", ref="A"):
    t = {"datasource": DS, "expr": expr, "refId": ref, "legendFormat": legend or "__auto"}
    if instant:
        t.update(instant=True, range=False)
    if fmt != "time_series":
        t["format"] = fmt
    return t


def thresholds(*steps):
    """steps: (value|None, colour) pairs, first value None (base)."""
    return {"mode": "absolute", "steps": [{"value": v, "color": c} for v, c in steps]}


def by_name(name, colour):
    return {
        "matcher": {"id": "byName", "options": name},
        "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": colour}}],
    }


def panel(ptype, title, pos, targets, desc="", defaults=None, options=None, overrides=None):
    x, y, w, h = pos
    return {
        "id": next(_ids),
        "type": ptype,
        "title": title,
        "description": desc,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": targets,
        "fieldConfig": {"defaults": defaults or {}, "overrides": overrides or []},
        "options": options or {},
    }


def row(title, y):
    return {
        "id": next(_ids),
        "type": "row",
        "title": title,
        "collapsed": False,
        "datasource": DS,
        "gridPos": {"x": 0, "y": y, "w": 24, "h": 1},
        "targets": [],
        "panels": [],
    }


def kpi(
    title,
    pos,
    expr,
    unit,
    desc,
    steps,
    decimals=None,
    spark=True,
    mappings=None,
    text="value",
    legend="",
    no_value=None,
):
    # Card tooltips are dropped so titles fit an 8-card row; desc stays as documentation here.
    del desc
    defaults = {"unit": unit, "color": {"mode": "thresholds"}, "thresholds": thresholds(*steps)}
    if no_value:
        defaults["noValue"] = no_value
    if decimals is not None:
        defaults["decimals"] = decimals
    if mappings:
        defaults["mappings"] = mappings
    return panel(
        "stat",
        title,
        pos,
        [target(expr, legend, instant=not spark)],
        "",
        defaults,
        {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "colorMode": "value",
            "graphMode": "area" if spark else "none",
            "justifyMode": "center",
            "textMode": text,
            "wideLayout": True,
            "showPercentChange": False,
            "orientation": "auto",
            "text": {"valueSize": 34, "titleSize": 12},
        },
    )


def series(
    title,
    pos,
    targets,
    unit,
    desc,
    colour=None,
    stacked=False,
    bars=False,
    decimals=None,
    overrides=None,
    threshold=None,
    minv=None,
    maxv=None,
):
    custom = {
        "drawStyle": "bars" if bars else "line",
        "lineWidth": 2,
        "fillOpacity": 85 if bars else 12,
        "gradientMode": "none" if bars else "opacity",
        "lineInterpolation": "smooth",
        "showPoints": "never",
        "barAlignment": 0,
        "spanNulls": True,
        "axisBorderShow": False,
        "axisPlacement": "auto",
        "stacking": {"mode": "normal" if stacked else "none", "group": "A"},
        "thresholdsStyle": {"mode": "dashed" if threshold is not None else "off"},
    }
    defaults = {
        "unit": unit,
        "custom": custom,
        "color": {"mode": "fixed", "fixedColor": colour} if colour else {"mode": "palette-classic"},
    }
    if threshold is not None:
        defaults["thresholds"] = thresholds((None, "transparent"), (threshold, BAD))
    if decimals is not None:
        defaults["decimals"] = decimals
    if minv is not None:
        defaults["min"] = minv
    if maxv is not None:
        defaults["max"] = maxv
    return panel(
        "timeseries",
        title,
        pos,
        targets,
        desc,
        defaults,
        {
            "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
        overrides,
    )


PSI_STEPS = [(None, GOOD), (0.1, WARN), (0.2, BAD)]
DRIFT_NO_DATA = "Not enough traffic (< 100 in 15 min)"


def status_map(task_words):
    """churn_ops_last_status values -1 / 0 / 1 to words and colours."""
    colours = (BAD, GREY, GOOD)
    return [
        {
            "type": "value",
            "options": {
                str(v): {"text": w, "color": c, "index": i}
                for i, (v, w, c) in enumerate(zip((-1, 0, 1), task_words, colours, strict=True))
            },
        }
    ]


def ops_status(task: str) -> str:
    return f'max(churn_ops_last_status{{job="churn-ops",task="{task}"}})'


def ops_time(task: str) -> str:
    return f'max(churn_ops_last_run_timestamp_seconds{{job="churn-ops",task="{task}"}}) * 1000'


def drift_panels(y: int) -> list:
    psi_bars = panel(
        "bargauge",
        "Most drifted fields (PSI, last 15 min)",
        (0, y, 12, 10),
        [
            target(
                'sort_desc(topk(8, sum by (feature) (churn:feature_psi:15m{feature!="_score"})))',
                "{{feature}}",
                instant=True,
            )
        ],
        "The 8 request fields that moved most vs the training data of the served bundle "
        "(Population Stability Index). Below 0.1 stable, 0.1-0.2 watch, above 0.2 drift "
        "(FeatureDrift alert).",
        {
            "unit": "none",
            "decimals": 2,
            "min": 0,
            "max": 1,
            "color": {"mode": "thresholds"},
            "thresholds": thresholds(*PSI_STEPS),
            "noValue": DRIFT_NO_DATA,
        },
        {
            "orientation": "horizontal",
            "displayMode": "basic",
            "showUnfilled": True,
            "valueMode": "color",
            "namePlacement": "left",
            "sizing": "auto",
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
        },
    )
    return [
        psi_bars,
        kpi(
            "Score drift (PSI)",
            (12, y, 4, 5),
            'max(churn:feature_psi:15m{feature="_score"})',
            "none",
            "",
            PSI_STEPS,
            decimals=2,
            spark=False,
            no_value="Low traffic",
        ),
        kpi(
            "Requests in drift window",
            (12, y + 5, 4, 5),
            "sum(churn:drift_volume:15m) or vector(0)",
            "short",
            "",
            [(None, GREY), (100, NAVY)],
            decimals=0,
        ),
        kpi(
            "Last retrain",
            (16, y, 4, 5),
            ops_status("retrain"),
            "none",
            "",
            [(None, GREY)],
            spark=False,
            mappings=status_map(("Failed / rejected", "No new data", "New challenger")),
            no_value="Never run",
        ),
        kpi(
            "Last retrain at",
            (16, y + 5, 4, 5),
            ops_time("retrain"),
            "dateTimeFromNow",
            "",
            [(None, NAVY)],
            spark=False,
            no_value="Never run",
        ),
        kpi(
            "Last auto-deploy",
            (20, y, 4, 5),
            ops_status("deploy"),
            "none",
            "",
            [(None, GREY)],
            spark=False,
            mappings=status_map(("Rolled back", "Up to date", "Deployed")),
            no_value="Agent not run",
        ),
        kpi(
            "Last deploy check at",
            (20, y + 5, 4, 5),
            ops_time("deploy"),
            "dateTimeFromNow",
            "",
            [(None, NAVY)],
            spark=False,
            no_value="Agent not run",
        ),
    ]


RISK = [by_name("low", GOOD), by_name("medium", WARN), by_name("high", BAD)]
ROUTES = [
    by_name(r, c)
    for r, c in (
        ("/predict", BLUE),
        ("/explain", ORANGE),
        ("/ready", VIOLET),
        ("/health", GOLD),
        ("unmatched", GREY),
    )
]
STATUS = [
    by_name(s, c)
    for s, c in (("200", GOOD), ("422", GOLD), ("404", GREY), ("500", BAD), ("503", BAD))
]

HEADER = f"""<div style="background:linear-gradient(90deg,{NAVY} 0%,{BLUE} 100%);color:#ffffff;\
padding:14px 22px;border-radius:4px;font-family:'Segoe UI',Inter,Arial,sans-serif;height:100%;\
box-sizing:border-box">
<div style="font-size:22px;font-weight:600;letter-spacing:.2px">Customer Churn Scoring &middot; \
Production Output</div>
<div style="font-size:13px;opacity:.88;margin-top:4px">Prediction volume, risk mix, service \
health and model in service &middot; Source: Prometheus, 15 s scrape &middot; SLO: p95 &lt; \
100 ms, 5xx &lt; 1 % &middot; Scores are calibrated churn probabilities for prioritising \
outreach.</div></div>"""


def build() -> dict:
    p: list[dict] = []
    p.append(panel("text", "", (0, 0, 24, 3), [], options={"mode": "html", "content": HEADER}))
    p[-1]["transparent"] = True

    # Executive summary: 8 KPI cards.
    p.append(row("Executive summary", 3))
    y = 4
    p += [
        kpi(
            "API status",
            (0, y, 3, 5),
            f"up{{{JOB}}}",
            "none",
            "Prometheus scrape of the API.",
            [(None, BAD), (1, GOOD)],
            spark=False,
            mappings=[
                {
                    "type": "value",
                    "options": {
                        "0": {"text": "DOWN", "color": BAD},
                        "1": {"text": "ONLINE", "color": GOOD},
                    },
                }
            ],
        ),
        kpi(
            "Model version",
            (3, y, 3, 5),
            "max by (model_version) (model_info) or on() "
            'label_replace(vector(0), "model_version", "No model", "", "")',
            "none",
            "Model bundle the API is serving (MODEL_VERSION); red when none is loaded.",
            [(None, BAD), (1, NAVY)],
            spark=False,
            text="name",
            legend="{{model_version}}",
        ),
        kpi(
            "Predictions",
            (6, y, 3, 5),
            f"sum(increase(churn_predictions_total{{{MV}}}[$__range]))",
            "short",
            "Predictions served in the selected time range.",
            [(None, NAVY)],
            decimals=0,
            spark=False,
        ),
        kpi(
            "Throughput",
            (9, y, 3, 5),
            f'sum(rate(http_requests_total{{{JOB},route="/predict"}}[1m]))',
            "reqps",
            "POST /predict requests per second (1 m rate).",
            [(None, BLUE)],
            decimals=1,
        ),
        kpi(
            "Error rate",
            (12, y, 3, 5),
            ERR_PCT,
            "percent",
            "5xx share of /predict + /explain. Alert fires above 1 %.",
            [(None, GOOD), (1, BAD)],
            decimals=2,
        ),
        kpi(
            "p95 latency",
            (15, y, 3, 5),
            "histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket"
            '{route="/predict"}[1m]))) * 1000',
            "ms",
            "95th percentile latency of /predict. SLO 100 ms.",
            [(None, GOOD), (100, WARN), (200, BAD)],
            decimals=0,
        ),
        kpi(
            "High risk",
            (18, y, 3, 5),
            f'sum(rate(churn_predictions_total{{risk_level="high",{MV}}}[5m])) / '
            f"sum(rate(churn_predictions_total{{{MV}}}[5m]))",
            "percentunit",
            "Share of predictions labelled high risk (5 m window).",
            [(None, ORANGE)],
            decimals=1,
        ),
        kpi(
            "Avg score",
            (21, y, 3, 5),
            f"sum(rate(churn_score_sum{{{MV}}}[5m])) / sum(rate(churn_score_count{{{MV}}}[5m]))",
            "percentunit",
            "Mean calibrated churn score of served predictions (5 m window).",
            [(None, PURPLE)],
            decimals=1,
        ),
    ]

    # Business output.
    p.append(row("Business output · risk segmentation", 9))
    y = 10
    p.append(
        panel(
            "piechart",
            "Predictions by risk level",
            (0, y, 6, 9),
            [
                target(
                    f"sum by (risk_level) (increase(churn_predictions_total{{{MV}}}[$__range]))",
                    "{{risk_level}}",
                    instant=True,
                )
            ],
            "Risk mix of predictions in the selected range.",
            {"unit": "short", "decimals": 0, "color": {"mode": "palette-classic"}},
            {
                "pieType": "donut",
                "displayLabels": ["percent"],
                "legend": {
                    "displayMode": "table",
                    "placement": "bottom",
                    "showLegend": True,
                    "values": ["value", "percent"],
                },
                "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                "tooltip": {"mode": "single"},
            },
            RISK,
        )
    )
    p.append(
        series(
            "Prediction volume by risk level",
            (6, y, 12, 9),
            [
                target(
                    f"sum by (risk_level) (increase(churn_predictions_total{{{MV}}}[$__interval]))",
                    "{{risk_level}}",
                )
            ],
            "short",
            "Predictions per interval, stacked by risk level.",
            stacked=True,
            bars=True,
            decimals=0,
            overrides=RISK,
        )
    )
    p[-1]["interval"] = "1m"
    p.append(
        panel(
            "bargauge",
            "Churn score distribution",
            (18, y, 6, 9),
            [
                target(
                    f"sum by (le) (increase(churn_score_bucket{{{MV}}}[$__range]))",
                    "{{le}}",
                    instant=True,
                    fmt="heatmap",
                )
            ],
            "Predictions per score bucket (upper bound) in the selected range.",
            {
                "unit": "short",
                "decimals": 0,
                "min": 0,
                "color": {"mode": "fixed", "fixedColor": BLUE},
            },
            {
                "orientation": "horizontal",
                "displayMode": "basic",
                "showUnfilled": True,
                "valueMode": "color",
                "namePlacement": "left",
                "sizing": "auto",
                "text": {"valueSize": 16, "titleSize": 13},
                "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            },
        )
    )
    y = 19
    p.append(
        series(
            "Average churn probability trend",
            (0, y, 12, 7),
            [
                target(
                    f"sum by (model_version) (rate(churn_score_sum{{{MV}}}[5m])) / "
                    f"sum by (model_version) (rate(churn_score_count{{{MV}}}[5m]))",
                    "{{model_version}}",
                )
            ],
            "percentunit",
            "Mean calibrated score per model version (5 m window).",
            decimals=1,
            minv=0,
            maxv=1,
        )
    )
    p.append(
        series(
            "High-risk share trend",
            (12, y, 12, 7),
            [
                target(
                    f'sum(rate(churn_predictions_total{{risk_level="high",{MV}}}[5m])) / '
                    f"sum(rate(churn_predictions_total{{{MV}}}[5m]))",
                    "high-risk share",
                )
            ],
            "percentunit",
            "Share of high-risk predictions (5 m window).",
            colour=ORANGE,
            decimals=1,
            minv=0,
            maxv=1,
        )
    )

    # Service performance.
    p.append(row("Service performance", 26))
    y = 27
    p.append(
        series(
            "Requests/s by route",
            (0, y, 8, 8),
            [target(f"sum by (route) (rate(http_requests_total{{{JOB}}}[1m]))", "{{route}}")],
            "reqps",
            "Request rate per route template.",
            decimals=1,
            overrides=ROUTES,
        )
    )
    lat = 'rate(http_request_duration_seconds_bucket{{route="/predict"}}[1m])'
    p.append(
        series(
            "Latency /predict (p50 · p95 · p99)",
            (8, y, 8, 8),
            [
                target(
                    f"histogram_quantile({q}, sum by (le) ({lat.format()})) * 1000", name, ref=ref
                )
                for q, name, ref in ((0.5, "p50", "A"), (0.95, "p95", "B"), (0.99, "p99", "C"))
            ],
            "ms",
            "Latency percentiles of /predict. Dashed line = 100 ms SLO.",
            decimals=0,
            threshold=100,
            minv=0,
            overrides=[by_name("p50", BLUE), by_name("p95", NAVY), by_name("p99", ORANGE)],
        )
    )
    p.append(
        series(
            "Error rate %",
            (16, y, 8, 8),
            [target(ERR_PCT, "5xx %")],
            "percent",
            "5xx share of scored requests. Dashed line = 1 % alert threshold.",
            colour=BAD,
            decimals=2,
            threshold=1,
            minv=0,
        )
    )
    y = 35
    p.append(
        series(
            "Responses by status code",
            (0, y, 12, 7),
            [
                target(
                    f"sum by (status) (increase(http_requests_total{{{JOB}}}[$__interval]))",
                    "{{status}}",
                )
            ],
            "short",
            "Responses per interval, stacked by HTTP status.",
            stacked=True,
            bars=True,
            decimals=0,
            overrides=STATUS,
        )
    )
    p[-1]["interval"] = "1m"
    p.append(
        panel(
            "bargauge",
            "Requests by route (selected range)",
            (12, y, 12, 7),
            [
                target(
                    f"sort_desc(sum by (route) (increase(http_requests_total{{{JOB}}}[$__range])))",
                    "{{route}}",
                    instant=True,
                )
            ],
            "Total requests per route in the selected range.",
            {
                "unit": "short",
                "decimals": 0,
                "min": 0,
                "color": {"mode": "fixed", "fixedColor": BLUE},
            },
            {
                "orientation": "horizontal",
                "displayMode": "basic",
                "showUnfilled": True,
                "valueMode": "color",
                "namePlacement": "left",
                "sizing": "auto",
                "text": {"valueSize": 16, "titleSize": 13},
                "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            },
            ROUTES,
        )
    )

    # Model & platform.
    p.append(row("Model & platform", 42))
    y = 43
    p.append(
        panel(
            "state-timeline",
            "Model in service over time",
            (0, y, 12, 7),
            [target("max by (model_version) (model_info)", "{{model_version}}")],
            "Which model bundle served traffic when. Promotions and rollbacks show as changes.",
            {
                "color": {"mode": "palette-classic"},
                "custom": {"fillOpacity": 80, "lineWidth": 0},
                "mappings": [{"type": "value", "options": {"1": {"text": "serving"}}}],
            },
            {
                "showValue": "never",
                "mergeValues": True,
                "alignValue": "left",
                "rowHeight": 0.8,
                "legend": {"displayMode": "list", "placement": "bottom", "showLegend": False},
            },
            [by_name("v1", BLUE), by_name("v2", ORANGE)],
        )
    )
    p.append(
        panel(
            "table",
            "Firing alerts",
            (12, y, 12, 7),
            [target('ALERTS{alertstate="firing"}', "", instant=True, fmt="table")],
            "Alerts Prometheus is firing now (ApiDown, HighErrorRate).",
            {
                "custom": {"align": "left", "cellOptions": {"type": "auto"}},
                "noValue": "No alerts firing",
            },
            {"showHeader": True, "cellHeight": "sm"},
            [
                {
                    "matcher": {"id": "byName", "options": "alertname"},
                    "properties": [
                        {
                            "id": "custom.cellOptions",
                            "value": {"type": "color-background", "mode": "basic"},
                        },
                        {"id": "color", "value": {"mode": "fixed", "fixedColor": BAD}},
                    ],
                }
            ],
        )
    )
    p[-1]["transformations"] = [
        {
            "id": "organize",
            "options": {
                "excludeByName": {
                    "Time": True,
                    "Value": True,
                    "__name__": True,
                    "alertstate": True,
                },
                "indexByName": {"alertname": 0, "severity": 1, "job": 2, "instance": 3},
            },
        }
    ]
    y = 50
    p.append(
        series(
            "API memory (RSS)",
            (0, y, 8, 7),
            [target(f"process_resident_memory_bytes{{{JOB}}}", "RSS")],
            "bytes",
            "Resident memory of the API process.",
            colour=VIOLET,
            minv=0,
        )
    )
    p.append(
        series(
            "API CPU usage",
            (8, y, 8, 7),
            [target(f"rate(process_cpu_seconds_total{{{JOB}}}[1m]) * 100", "CPU")],
            "percent",
            "CPU of the API process (100 % = one core).",
            colour=MAGENTA,
            decimals=1,
            minv=0,
        )
    )
    p.append(
        kpi(
            "API uptime",
            (16, y, 8, 7),
            f"time() - process_start_time_seconds{{{JOB}}}",
            "s",
            "Time since the API container last started. Resets on deploy, switch or rollback.",
            [(None, NAVY)],
            decimals=0,
            spark=False,
        )
    )
    p.append(row("Drift & automation", 57))
    p += drift_panels(58)

    return {
        "id": None,
        "uid": "churn-api",
        "title": "Churn API",
        "description": "Production output of the churn scoring API (Power BI-style layout).",
        "tags": ["churn", "production", "mlops"],
        "editable": False,
        "graphTooltip": 1,
        "refresh": "10s",
        "time": {"from": "now-1h", "to": "now"},
        "timepicker": {"refresh_intervals": ["10s", "30s", "1m", "5m", "15m"]},
        "schemaVersion": 39,
        "version": 2,
        "templating": {
            "list": [
                {
                    "name": "model_version",
                    "label": "Model version",
                    "type": "query",
                    "datasource": DS,
                    "query": {"query": "label_values(model_info, model_version)", "refId": "mv"},
                    "definition": "label_values(model_info, model_version)",
                    "refresh": 2,
                    "includeAll": True,
                    "multi": True,
                    "allValue": ".*",
                    "current": {"selected": True, "text": ["All"], "value": ["$__all"]},
                    "sort": 1,
                }
            ]
        },
        "annotations": {"list": []},
        "links": [
            {
                "title": "Prometheus alerts",
                "type": "link",
                "url": "http://localhost:9090/alerts",
                "targetBlank": True,
                "icon": "bolt",
            },
            {
                "title": "MLflow",
                "type": "link",
                "url": "http://localhost:5001",
                "targetBlank": True,
                "icon": "info",
            },
            {
                "title": "API docs",
                "type": "link",
                "url": "http://localhost:8000/docs",
                "targetBlank": True,
                "icon": "doc",
            },
        ],
        "panels": p,
    }


EXEC_OUT = OUT.parent / "churn-executive.json"


def header(title: str, subtitle: str) -> str:
    return (
        f'<div style="background:linear-gradient(90deg,{NAVY} 0%,{BLUE} 100%);color:#ffffff;'
        "padding:14px 22px;border-radius:4px;font-family:'Segoe UI',Inter,Arial,sans-serif;"
        'height:100%;box-sizing:border-box">'
        f'<div style="font-size:22px;font-weight:600;letter-spacing:.2px">{title}</div>'
        f'<div style="font-size:13px;opacity:.88;margin-top:4px">{subtitle}</div></div>'
    )


def bars(title, pos, expr, unit, desc, colour=BLUE, decimals=0, overrides=None, maxv=None):
    label = expr.split("sum by (")[1].split(")")[0]  # bar names come from the grouping label
    defaults = {"unit": unit, "decimals": decimals, "min": 0}
    defaults["color"] = {"mode": "fixed", "fixedColor": colour}
    if maxv is not None:
        defaults["max"] = maxv
    return panel(
        "bargauge",
        title,
        pos,
        [target(expr, "{{" + label + "}}", instant=True)],
        desc,
        defaults,
        {
            "orientation": "horizontal",
            "displayMode": "basic",
            "showUnfilled": True,
            "valueMode": "color",
            "namePlacement": "top",
            "sizing": "auto",
            "text": {"valueSize": 16, "titleSize": 13},
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
        },
        overrides,
    )


def inc(metric: str, sel: str = "", by: str = "") -> str:
    """Exact growth of a counter over the dashboard range (customers scored in the period).

    increase() extrapolates to the window edges (7,043 customers read as ~7,570), which is wrong
    for executive totals. max - min per series is exact as long as the API did not restart
    mid-range; business series start at 0 when a bundle loads, so a scoring run is counted fully.
    """
    agg = f"sum by ({by}) " if by else "sum"
    sel = f"{metric}{{{sel}}}[$__range]"
    return f"{agg}(max_over_time({sel}) - min_over_time({sel}))"


def _load_campaign():
    """src/churn/campaign.py read on its own, so this script stays stdlib-only."""
    path = Path(__file__).resolve().parents[1] / "src/churn/campaign.py"
    spec = importlib.util.spec_from_file_location("campaign", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAMPAIGN = _load_campaign()
COST, SAVED = "churn_campaign_cost_dollars_total", "churn_campaign_expected_saved_dollars_total"
PRED, SEG = "churn_predictions_total", "churn_segment_predictions_total"
REV, ACT = "churn_scored_monthly_charges_total", "churn_suggested_actions_total"
HIGH = 'risk_level="high"'
ACTIVE = 'risk_level=~"high|medium"'
HEALTH = (
    f"min(up{{{JOB}}}) * on() ({ERR_PCT} < bool 1)"
    " * on() ((count(model_info) or vector(0)) > bool 0)"
)
CONTRACTS = [
    by_name(c, col)
    for c, col in (("Month-to-month", BAD), ("One year", ORANGE), ("Two year", BLUE))
]
LIMITS = f"""<div style="font-family:'Segoe UI',Inter,Arial,sans-serif;font-size:13px;\
line-height:1.55">
<ul style="margin:0;padding-left:18px">
<li><b style="color:{BAD}">Fairness:</b> at the same threshold, senior customers who would stay \
are flagged as high risk more often (false-positive rate +16 points on held-out data). Review \
before making offers to this group.</li>
<li><b>Accuracy:</b> cards show validation numbers; the one-time final test confirmed them \
(AP 0.66, top-10% lift 3.0, all targets met).</li>
<li><b>Data:</b> the public IBM telco sample, one snapshot, not live billing data.</li>
<li><b>Revenue at risk</b> = monthly charges of high-risk customers. It is exposure, not a \
forecast of lost revenue.</li>
<li><b>Recommended actions</b> follow each customer's main reason for risk (SHAP), e.g. a \
month-to-month contract leads to "discuss a longer-term contract". They are suggestions for staff; \
their effect on retention has not been measured yet.</li>
</ul></div>"""


CAMPAIGN_TEXT = f"""<div style="font-family:'Segoe UI',Inter,Arial,sans-serif;font-size:13px;\
line-height:1.55">
If the care team calls every medium and high-risk customer scored in the period: each call costs \
${CAMPAIGN.CONTACT_COST:.0f} plus an offer worth {CAMPAIGN.OFFER_MONTHS} month of the bill; \
{CAMPAIGN.SUCCESS_RATE:.0%} of customers who would have left are kept; a kept customer is worth \
{CAMPAIGN.MONTHS_KEPT} months of revenue. <b>Expected</b> values use each customer's churn \
probability. The assumptions are examples (<code>src/churn/campaign.py</code>); on validation data \
calling everyone above the current threshold earned about $26K on 1,056 customers \
(<code>reports/profit_curve.md</code>).
</div>"""


DRIFT_TEXT = f"""<div style="font-family:'Segoe UI',Inter,Arial,sans-serif;font-size:13px;\
line-height:1.55">
The model is only as good as its match with today's customers. This card compares the last 15 \
minutes of scored customers with the data the model was trained on (contract, tenure, charges, \
services). <b style="color:{BAD}">Different</b> means the risk numbers above may be off: the data \
team retrains and reviews the model before it is trusted again. It does not measure accuracy \
directly: we only learn who actually left later.</div>"""


def build_executive() -> dict:
    p: list[dict] = []
    p.append(
        panel(
            "text",
            "",
            (0, 0, 24, 3),
            [],
            options={
                "mode": "html",
                "content": header(
                    "Customer Retention &middot; Executive Overview",
                    "Which customers are likely to leave, how much monthly revenue they "
                    "represent, and what the care team should do. Figures cover customers scored "
                    "in the selected period (default: last 24 h; run "
                    "<code>scripts/score_portfolio.py</code> daily).",
                ),
            },
        )
    )
    p[-1]["transparent"] = True

    p.append(row("At a glance", 3))
    y = 4
    p += [
        kpi(
            "Customers scored",
            (0, y, 4, 5),
            inc(PRED),
            "locale",
            "",
            [(None, NAVY)],
            decimals=0,
            spark=False,
        ),
        kpi(
            "High-risk customers",
            (4, y, 4, 5),
            inc(PRED, HIGH),
            "locale",
            "",
            [(None, BAD)],
            decimals=0,
            spark=False,
        ),
        kpi(
            "High-risk share",
            (8, y, 4, 5),
            f"{inc(PRED, HIGH)} / {inc(PRED)}",
            "percentunit",
            "",
            [(None, ORANGE)],
            decimals=1,
            spark=False,
        ),
        kpi(
            "Monthly revenue at risk",
            (12, y, 4, 5),
            inc(REV, HIGH),
            "currencyUSD",
            "",
            [(None, BAD)],
            decimals=0,
            spark=False,
        ),
        kpi(
            "Revenue at risk share",
            (16, y, 4, 5),
            f"{inc(REV, HIGH)} / {inc(REV)}",
            "percentunit",
            "",
            [(None, ORANGE)],
            decimals=1,
            spark=False,
        ),
        kpi(
            "System health",
            (20, y, 4, 5),
            HEALTH,
            "none",
            "",
            [(None, BAD), (1, GOOD)],
            spark=False,
            no_value="UNKNOWN",
            mappings=[
                {
                    "type": "value",
                    "options": {
                        "0": {"text": "ATTENTION", "color": BAD},
                        "1": {"text": "HEALTHY", "color": GOOD},
                    },
                }
            ],
        ),
    ]

    p.append(row("Where is the risk", 9))
    y = 10
    p.append(
        bars(
            "High-risk customers by contract",
            (0, y, 8, 8),
            f"sort_desc({inc(SEG, HIGH, 'contract')})",
            "short",
            "Number of high-risk customers per contract type.",
            colour=BAD,
            overrides=CONTRACTS,
        )
    )
    p.append(
        bars(
            "High-risk share by customer tenure",
            (8, y, 8, 8),
            f"sort_desc({inc(SEG, HIGH, 'tenure_band')} / {inc(SEG, '', 'tenure_band')})",
            "percentunit",
            "Share of customers in each tenure band that are high risk.",
            colour=ORANGE,
            decimals=1,
            maxv=1,
        )
    )
    p.append(
        panel(
            "piechart",
            "Monthly revenue at risk by contract",
            (16, y, 8, 8),
            [target(inc(REV, HIGH, "contract"), "{{contract}}", instant=True)],
            "Monthly charges of high-risk customers, split by contract type.",
            {"unit": "currencyUSD", "decimals": 0, "color": {"mode": "palette-classic"}},
            {
                "pieType": "donut",
                "displayLabels": ["percent"],
                "legend": {
                    "displayMode": "table",
                    "placement": "right",
                    "showLegend": True,
                    "values": ["value", "percent"],
                },
                "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                "tooltip": {"mode": "single"},
            },
            CONTRACTS,
        )
    )

    p.append(row("What the care team should do", 18))
    y = 19
    p.append(
        bars(
            "Recommended actions (high and medium risk)",
            (0, y, 12, 9),
            f"sort_desc({inc(ACT, ACTIVE, 'action')})",
            "short",
            "How many customers each suggested action applies to.",
            colour=NAVY,
        )
    )
    seg = panel(
        "table",
        "High-risk customers by segment",
        (12, y, 12, 9),
        [
            target(
                f"sort_desc({inc(SEG, HIGH, 'contract, tenure_band')})",
                "",
                instant=True,
                fmt="table",
            )
        ],
        "Where to focus: high-risk customers per contract type and tenure band.",
        {"custom": {"align": "left", "cellOptions": {"type": "auto"}}, "decimals": 0},
        {
            "showHeader": True,
            "cellHeight": "sm",
            "sortBy": [{"displayName": "High-risk customers", "desc": True}],
        },
        [
            {
                "matcher": {"id": "byName", "options": "High-risk customers"},
                "properties": [
                    {
                        "id": "custom.cellOptions",
                        "value": {"type": "gauge", "mode": "basic", "valueDisplayMode": "text"},
                    },
                    {"id": "color", "value": {"mode": "continuous-YlRd"}},
                ],
            }
        ],
    )
    seg["transformations"] = [
        {
            "id": "organize",
            "options": {
                "excludeByName": {"Time": True},
                "indexByName": {"contract": 0, "tenure_band": 1, "Value": 2},
                "renameByName": {
                    "contract": "Contract",
                    "tenure_band": "Tenure",
                    "Value": "High-risk customers",
                },
            },
        }
    ]
    p.append(seg)

    p.append(row("Is a retention campaign worth it?", 28))
    y = 29
    p += [
        kpi(
            "Customers to call",
            (0, y, 4, 5),
            inc(PRED, ACTIVE),
            "locale",
            "",
            [(None, NAVY)],
            decimals=0,
            spark=False,
        ),
        kpi(
            "Campaign cost",
            (4, y, 4, 5),
            inc(COST),
            "currencyUSD",
            "",
            [(None, ORANGE)],
            decimals=0,
            spark=False,
        ),
        kpi(
            "Expected revenue kept",
            (8, y, 4, 5),
            inc(SAVED),
            "currencyUSD",
            "",
            [(None, GOOD)],
            decimals=0,
            spark=False,
        ),
        kpi(
            "Expected profit",
            (12, y, 4, 5),
            f"{inc(SAVED)} - {inc(COST)}",
            "currencyUSD",
            "",
            [(None, BAD), (0, GOOD)],
            decimals=0,
            spark=False,
        ),
        panel(
            "text",
            "How this is calculated",
            (16, y, 8, 5),
            [],
            options={"mode": "html", "content": CAMPAIGN_TEXT},
        ),
    ]

    p.append(row("Trend", 34))
    y = 35
    ratio = f"sum(increase({PRED}{{{HIGH}}}[$__interval])) / sum(increase({PRED}[$__interval]))"
    p.append(
        series(
            "High-risk share over time",
            (0, y, 12, 8),
            [target(ratio, "high-risk share")],
            "percentunit",
            "Share of scored customers that are high risk.",
            colour=ORANGE,
            decimals=1,
            minv=0,
            maxv=1,
        )
    )
    p[-1]["interval"] = "5m"
    p.append(
        series(
            "Monthly revenue scored, by risk level",
            (12, y, 12, 8),
            [target(f"sum by (risk_level) (increase({REV}[$__interval]))", "{{risk_level}}")],
            "currencyUSD",
            "Monthly charges of scored customers per interval.",
            stacked=True,
            bars=True,
            decimals=0,
            overrides=RISK,
        )
    )
    p[-1]["interval"] = "5m"

    p.append(row("Can we trust the numbers?", 43))
    y = 44
    p += [
        kpi(
            "Model in service",
            (0, y, 4, 6),
            "max by (model_version) (model_info) or on() "
            'label_replace(vector(0), "model_version", "No model", "", "")',
            "none",
            "",
            [(None, BAD), (1, NAVY)],
            spark=False,
            text="name",
            legend="{{model_version}}",
        ),
        panel(
            "gauge",
            "Ranking quality (AP)",
            (4, y, 4, 6),
            [target('max(model_validation_metric{metric="ap"})', "AP", instant=True)],
            "Average precision on validation. Target 0.60; random ranking scores 0.27.",
            {
                "unit": "none",
                "decimals": 2,
                "min": 0,
                "max": 1,
                "color": {"mode": "thresholds"},
                "thresholds": thresholds((None, BAD), (0.6, GOOD)),
            },
            {
                "showThresholdMarkers": True,
                "showThresholdLabels": False,
                "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            },
        ),
        kpi(
            "Churners caught (recall)",
            (8, y, 4, 6),
            'max(model_validation_metric{metric="recall"})',
            "percentunit",
            "",
            [(None, BAD), (0.7, GOOD)],
            decimals=0,
            spark=False,
        ),
        kpi(
            "Top-10% lift",
            (12, y, 4, 6),
            'max(model_validation_metric{metric="lift_at_10"})',
            "suffix:×",
            "",
            [(None, BAD), (2.5, GOOD)],
            decimals=1,
            spark=False,
        ),
        panel(
            "text",
            "Known issues and limits",
            (16, y, 8, 6),
            [],
            options={"mode": "html", "content": LIMITS},
        ),
    ]
    p.append(row("Are today's customers like the ones the model learned from?", 50))
    p += [
        kpi(
            "Customer mix vs training data",
            (0, 51, 8, 5),
            'max(churn:feature_psi:15m{feature!="_score"})',
            "none",
            "",
            PSI_STEPS,
            spark=False,
            mappings=[
                {
                    "type": "range",
                    "options": {"from": lo, "to": hi, "result": {"text": text, "index": i}},
                }
                for i, (lo, hi, text) in enumerate(
                    (
                        (0, 0.1, "Similar to training"),
                        (0.1, 0.2, "Some change - watch"),
                        (0.2, 1000, "Different - review model"),
                    )
                )
            ],
            no_value="Not enough recent traffic",
        ),
        panel(
            "text",
            "What this means",
            (8, 51, 16, 5),
            [],
            options={"mode": "html", "content": DRIFT_TEXT},
        ),
    ]

    return {
        "id": None,
        "uid": "churn-executive",
        "title": "Churn - Executive",
        "description": "Executive view for the senior management team: churn risk, revenue "
        "exposure, recommended actions and model trust.",
        "tags": ["churn", "executive", "smt"],
        "editable": False,
        "graphTooltip": 0,
        "refresh": "1m",
        "time": {"from": "now-24h", "to": "now"},
        "timepicker": {"refresh_intervals": ["1m", "5m", "15m", "1h"]},
        "schemaVersion": 39,
        "version": 1,
        "templating": {"list": []},
        "annotations": {"list": []},
        "links": [
            {
                "title": "Operations dashboard",
                "type": "link",
                "url": "/d/churn-api",
                "icon": "dashboard",
            }
        ],
        "panels": p,
    }


if __name__ == "__main__":
    ops = build()
    ops["links"].insert(
        0,
        {
            "title": "Executive dashboard",
            "type": "link",
            "url": "/d/churn-executive",
            "icon": "dashboard",
        },
    )
    OUT.write_text(json.dumps(ops, indent=2) + "\n")
    EXEC_OUT.write_text(json.dumps(build_executive(), indent=2) + "\n")
    print(f"wrote {OUT} and {EXEC_OUT}")
