"""Configure platform-metric monitoring within Azure Monitor's free allowances."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from deploy import APP, GROUP, SUBSCRIPTION, az

ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = "Microsoft.App/containerapps"
DASHBOARD = f"{GROUP}/providers/Microsoft.Portal/dashboards/chhupi-monitoring"


def put(resource_id: str, version: str, body: dict) -> dict:
    with NamedTemporaryFile(mode="w", suffix=".json") as request:
        json.dump(body, request)
        request.flush()
        return az(
            "rest",
            "--method",
            "put",
            "--url",
            f"https://management.azure.com{resource_id}?api-version={version}",
            "--body",
            "@" + request.name,
        )


def main() -> None:
    # Single resource and single time series per rule. No wildcard dimensions,
    # dynamic thresholds, notifications, log ingestion, or application polling.
    rules = [
        ("chhupi-high-memory", "WorkingSetBytes", "Average", 7 * 1024**3, []),
        ("chhupi-slow-response", "ResponseTime", "Average", 30000, []),
        (
            "chhupi-server-errors",
            "Requests",
            "Total",
            0,
            [{"name": "statusCodeCategory", "operator": "Include", "values": ["5xx"]}],
        ),
    ]
    existing = az("monitor", "metrics", "alert", "list", "--subscription", SUBSCRIPTION)
    other_rules = [
        rule
        for rule in existing
        if rule["name"] not in {r[0] for r in rules} and rule["enabled"]
    ]
    # Conservative guard: other rules can expand into many series. Do not assume
    # spare allowance when any unrelated enabled metric alert already exists.
    if other_rules:
        raise RuntimeError(
            "Review subscription-wide free alert allowance before adding rules."
        )
    definitions = az("monitor", "metrics", "list-definitions", "--resource", APP)
    available = {metric["name"]["value"] for metric in definitions}
    if not {rule[1] for rule in rules} <= available:
        raise RuntimeError("A required metric is not supported by this app.")
    charts = [
        ("Replicas", "Maximum", "Active replicas"),
        ("UsageNanoCores", "Average", "CPU use (nanocores)"),
        ("WorkingSetBytes", "Average", "Memory working set (bytes)"),
        ("Requests", "Total", "HTTP requests"),
        ("ResponseTime", "Average", "Average response time (ms, preview)"),
        ("RestartCount", "Maximum", "Container restart count"),
    ]
    parts = {
        "0": {
            "position": {"x": 0, "y": 0, "colSpan": 12, "rowSpan": 2},
            "metadata": {
                "type": "Extension/HubsExtension/PartType/MarkdownPart",
                "inputs": [],
                "settings": {
                    "content": {
                        "settings": {
                            "title": "Chhupi monitoring",
                            "content": "Platform metrics only. No synthetic requests or saved application logs. "
                            "Zero replicas is normal when idle. Missing data is not proof of failure. "
                            "ResponseTime is a preview metric and may be blank. "
                            "Alerts appear in Azure Monitor > Alerts; email/SMS is not configured.",
                        }
                    }
                },
            },
        }
    }
    for index, (metric, aggregation, title) in enumerate(charts):
        parts[str(index + 1)] = {
            "position": {
                "x": (index % 2) * 6,
                "y": 2 + (index // 2) * 4,
                "colSpan": 6,
                "rowSpan": 4,
            },
            "metadata": {
                "type": "Extension/HubsExtension/PartType/MonitorChartPart",
                "inputs": [
                    {
                        "name": "options",
                        "value": {
                            "chart": {
                                "metrics": [
                                    {
                                        "resourceMetadata": {"id": APP},
                                        "name": metric,
                                        "namespace": NAMESPACE,
                                        "aggregationType": {
                                            "Average": 4,
                                            "Maximum": 3,
                                            "Total": 1,
                                        }[aggregation],
                                    }
                                ],
                                "title": title,
                                "visualization": {
                                    "chartType": 2,
                                    "legendVisualization": {
                                        "isVisible": True,
                                        "position": 2,
                                    },
                                },
                                "timespan": {"relative": {"duration": 86400000}},
                            }
                        },
                    },
                    {"name": "sharedTimeRange", "isOptional": True},
                ],
                "settings": {},
            },
        }
    dashboard_body = {
        "location": "centralindia",
        "tags": {"hidden-title": "Chhupi monitoring"},
        "properties": {
            "lenses": [{"order": 0, "parts": list(parts.values())}],
            "metadata": {"model": {}},
        },
    }
    dashboard = put(DASHBOARD, "2022-12-01-preview", dashboard_body)
    deployed_alerts = []
    for name, metric, aggregation, threshold, dimensions in rules:
        rule_id = f"{GROUP}/providers/Microsoft.Insights/metricAlerts/{name}"
        rule = put(
            rule_id,
            "2018-03-01",
            {
                "location": "global",
                "properties": {
                    "description": "Chhupi platform metric. One static time series within the subscription free allowance. Portal only, no notifications.",
                    "severity": 2,
                    "enabled": True,
                    "scopes": [APP],
                    "evaluationFrequency": "PT1M",
                    "windowSize": "PT5M",
                    "autoMitigate": True,
                    "criteria": {
                        "odata.type": "Microsoft.Azure.Monitor.SingleResourceMultipleMetricCriteria",
                        "allOf": [
                            {
                                "name": "threshold",
                                "criterionType": "StaticThresholdCriterion",
                                "metricName": metric,
                                "metricNamespace": NAMESPACE,
                                "operator": "GreaterThan",
                                "threshold": threshold,
                                "timeAggregation": aggregation,
                                "dimensions": dimensions,
                            }
                        ],
                    },
                    "actions": [],
                },
            },
        )
        deployed_alerts.append(
            {
                "id": rule["id"],
                "name": name,
                "metric": metric,
                "enabled": rule["properties"]["enabled"],
            }
        )
    state = {
        "dashboard_id": dashboard["id"],
        "dashboard_url": f"https://portal.azure.com/#@19sanidhyagmail.onmicrosoft.com/dashboard/arm{DASHBOARD}",
        "alerts": deployed_alerts,
        "metric_alert_time_series": 3,
        "notifications": "Portal only",
        "saved_application_logs": False,
        "synthetic_availability_tests": False,
    }
    (ROOT / "deployment/monitoring-state.json").write_text(
        json.dumps(state, indent=2) + "\n"
    )
    (ROOT / "deployment/monitoring-dashboard.json").write_text(
        json.dumps(dashboard_body, indent=2) + "\n"
    )
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
