"""Live HTTP smoke test for the E-Commerce Purchase Intent API.

Usage:
    uv run python test.py
    uv run python test.py --url http://localhost:7860
    uv run python test.py --url https://<your-service>.onrender.com
"""

from __future__ import annotations

import argparse
import json
import sys

import requests

SAMPLE_SESSIONS = [
    (
        "high_intent_buyer",
        {
            "administrative": 4,
            "administrative_duration": 120.0,
            "informational": 1,
            "informational_duration": 35.0,
            "product_related": 38,
            "product_related_duration": 1650.0,
            "bounce_rates": 0.002,
            "exit_rates": 0.012,
            "page_values": 42.8,
            "special_day": 0.0,
            "month": "Nov",
            "operating_systems": 2,
            "browser": 2,
            "region": 1,
            "traffic_type": 2,
            "visitor_type": "New_Visitor",
            "weekend": True,
        },
    ),
    (
        "persuadable_browser",
        {
            "administrative": 2,
            "administrative_duration": 45.0,
            "informational": 0,
            "informational_duration": 0.0,
            "product_related": 22,
            "product_related_duration": 780.0,
            "bounce_rates": 0.01,
            "exit_rates": 0.03,
            "page_values": 10.5,
            "special_day": 0.0,
            "month": "May",
            "operating_systems": 2,
            "browser": 2,
            "region": 3,
            "traffic_type": 4,
            "visitor_type": "Returning_Visitor",
            "weekend": False,
        },
    ),
    (
        "window_shopper_bounce",
        {
            "administrative": 0,
            "administrative_duration": 0.0,
            "informational": 0,
            "informational_duration": 0.0,
            "product_related": 3,
            "product_related_duration": 25.0,
            "bounce_rates": 0.15,
            "exit_rates": 0.18,
            "page_values": 0.0,
            "special_day": 0.0,
            "month": "Mar",
            "operating_systems": 3,
            "browser": 2,
            "region": 1,
            "traffic_type": 1,
            "visitor_type": "Returning_Visitor",
            "weekend": False,
        },
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test E-Commerce Purchase Intent API")
    parser.add_argument("--url", default="http://localhost:7860", help="Service base URL")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    print(f"1) Checking GET {base}/health ...")
    r = requests.get(f"{base}/health", timeout=15)
    r.raise_for_status()
    print("   Health:", json.dumps(r.json(), indent=2))

    print(f"\n2) Checking GET {base}/model-info ...")
    r = requests.get(f"{base}/model-info", timeout=15)
    r.raise_for_status()
    info = r.json()
    print(f"   Model: {info['model_name']} | threshold={info['decision_threshold']}")

    print(f"\n3) Checking POST {base}/predict ...")
    for label, session in SAMPLE_SESSIONS:
        r = requests.post(f"{base}/predict", json=session, timeout=15)
        r.raise_for_status()
        res = r.json()
        print(
            f"   [{label:21s}] prob={res['purchase_probability']:.4f} | "
            f"buy={res['will_purchase']!s:5s} | action={res['marketing_action']:23s} | "
            f"{res['latency_ms']:.2f}ms"
        )

    print(f"\n4) Checking POST {base}/predict/batch ...")
    r = requests.post(
        f"{base}/predict/batch",
        json={"sessions": [s for _, s in SAMPLE_SESSIONS]},
        timeout=15,
    )
    r.raise_for_status()
    batch = r.json()
    print(f"   Batch count={batch['count']}, total_latency_ms={batch['total_latency_ms']}")
    print("\nAll API checks passed!")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"API smoke test failed: {exc}", file=sys.stderr)
        sys.exit(1)

