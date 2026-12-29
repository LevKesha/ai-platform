#!/usr/bin/env python3
"""Print the Olympus FinOps card from Cost Explorer.

Read-only. Calls `aws ce get-cost-and-usage` only.

Metric: UnblendedCost.
Granularity: MONTHLY.
Window: --start inclusive, --end exclusive (Cost Explorer convention).
Tax: the Cost Explorer SERVICE group named Tax. AWS total ex-tax is every
other SERVICE amount, including Amazon Registrar.
Grouping:
  EC2 = Amazon Elastic Compute Cloud - Compute + EC2 - Other
  Bedrock = Amazon Bedrock + every SERVICE whose name contains
  "Amazon Bedrock Edition" or starts with "Claude "
Top 5: the five largest grouped AWS services after Tax is removed and
Bedrock lines are folded into one Bedrock group. Bedrock is printed on
its own line even when it is outside that five.
Hours: (ex-tax + tax) / 4.75 through (ex-tax + tax) / 3.72, using the
cent-rounded card totals, then nearest whole hour.

Never prints account IDs or ARNs.

  python3 scripts/finops_card.py --start 2025-11-01 --end 2026-12-01
  python3 scripts/finops_card.py --start 2025-11-01 --end 2026-12-01 --profile Olympus-aws-toolkit
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DEFAULT_PROFILE = "Olympus-aws-toolkit"
DEFAULT_REGION = "us-east-1"
METRIC = "UnblendedCost"
GRANULARITY = "MONTHLY"
TAX_SERVICE = "Tax"
EC2_COMPUTE = "Amazon Elastic Compute Cloud - Compute"
EC2_OTHER = "EC2 - Other"
BEDROCK_SERVICE = "Amazon Bedrock"
HOURS_HIGH_RATE = Decimal("4.75")
HOURS_LOW_RATE = Decimal("3.72")
CENT = Decimal("0.01")
ACCOUNT_ID = re.compile(r"\b\d{12}\b")
ARN = re.compile(r"arn:aws:[^\s]+", re.IGNORECASE)

SHORT_NAMES = {
    "Amazon Elastic Container Service for Kubernetes": "EKS",
    "EC2": "EC2",
    "Amazon Elastic Load Balancing": "ELB",
    "Amazon Relational Database Service": "RDS",
    "AWS WAF": "WAF",
    "Amazon Virtual Private Cloud": "VPC",
    "Amazon Route 53": "Route 53",
    "AWS Secrets Manager": "Secrets Manager",
    "Amazon Registrar": "Registrar",
    "Bedrock": "Bedrock",
}

Runner = Callable[[list[str]], subprocess.CompletedProcess[str]]


def redact(text: str) -> str:
    """Strip account IDs and ARNs from operator-facing text."""
    return ACCOUNT_ID.sub("[account]", ARN.sub("[arn]", text))


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def hours_range(total_with_tax: Decimal) -> tuple[int, int]:
    low = (total_with_tax / HOURS_HIGH_RATE).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    high = (total_with_tax / HOURS_LOW_RATE).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    return int(low), int(high)


def is_bedrock(service: str) -> bool:
    return (
        service == BEDROCK_SERVICE
        or "Amazon Bedrock Edition" in service
        or service.startswith("Claude ")
    )


def group_name(service: str) -> str | None:
    if service == TAX_SERVICE:
        return None
    if service in {EC2_COMPUTE, EC2_OTHER}:
        return "EC2"
    if is_bedrock(service):
        return "Bedrock"
    return service


def short_name(grouped: str) -> str:
    return SHORT_NAMES.get(grouped, grouped)


def card_from_groups(groups: dict[str, Decimal]) -> dict[str, Any]:
    tax = money(groups.get(TAX_SERVICE, Decimal(0)))
    grouped: dict[str, Decimal] = defaultdict(lambda: Decimal(0))
    for service, amount in groups.items():
        name = group_name(service)
        if name is None:
            continue
        grouped[name] += amount
    aws_ex_tax = money(sum(grouped.values(), Decimal(0)))
    bedrock = money(grouped.get("Bedrock", Decimal(0)))
    ranked = sorted(
        ((name, amount) for name, amount in grouped.items() if name != "Bedrock"),
        key=lambda item: (-item[1], item[0]),
    )
    top5 = [
        {"name": short_name(name), "amount": money(amount)}
        for name, amount in ranked[:5]
    ]
    hours_low, hours_high = hours_range(aws_ex_tax + tax)
    return {
        "aws_ex_tax": aws_ex_tax,
        "tax": tax,
        "bedrock": bedrock,
        "top5": top5,
        "hours_low": hours_low,
        "hours_high": hours_high,
        "total_with_tax": aws_ex_tax + tax,
    }


def _ce_command(
    start: str,
    end: str,
    profile: str,
    region: str,
    token: str | None,
) -> list[str]:
    cmd = [
        "aws",
        "ce",
        "get-cost-and-usage",
        "--profile",
        profile,
        "--region",
        region,
        "--time-period",
        f"Start={start},End={end}",
        "--granularity",
        GRANULARITY,
        "--metrics",
        METRIC,
        "--group-by",
        "Type=DIMENSION,Key=SERVICE",
        "--output",
        "json",
    ]
    if token:
        cmd.extend(["--next-page-token", token])
    return cmd


def fetch_groups(
    start: str,
    end: str,
    profile: str,
    region: str,
    runner: Runner | None = None,
) -> dict[str, Decimal]:
    run = runner or (
        lambda cmd: subprocess.run(cmd, capture_output=True, text=True, check=False)
    )
    totals: dict[str, Decimal] = defaultdict(lambda: Decimal(0))
    token: str | None = None
    while True:
        proc = run(_ce_command(start, end, profile, region, token))
        if proc.returncode != 0:
            err = redact((proc.stderr or proc.stdout or "Cost Explorer failed").strip())
            raise SystemExit(err or "Cost Explorer failed")
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise SystemExit("Cost Explorer returned invalid JSON") from exc
        for row in payload.get("ResultsByTime", []):
            for group in row.get("Groups", []):
                keys = group.get("Keys") or []
                if not keys:
                    continue
                amount = Decimal(str(group["Metrics"][METRIC]["Amount"]))
                totals[keys[0]] += amount
        token = payload.get("NextPageToken")
        if not token:
            break
    return dict(totals)


def format_card(card: dict[str, Any], start: str, end: str) -> str:
    lines = [
        f"window {start} -> {end} (end exclusive)",
        f"metric {METRIC}",
        f"granularity {GRANULARITY}",
        "tax SERVICE Tax",
        f"aws_ex_tax {card['aws_ex_tax']:.2f}",
        f"tax {card['tax']:.2f}",
        f"bedrock {card['bedrock']:.2f}",
        "top5",
    ]
    for row in card["top5"]:
        lines.append(f"  {row['name']} {row['amount']:.2f}")
    lines.append(f"hours {card['hours_low']}-{card['hours_high']}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True, help="Inclusive start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Exclusive end date YYYY-MM-DD")
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--region", default=DEFAULT_REGION)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, runner: Runner | None = None) -> int:
    args = parse_args(argv)
    groups = fetch_groups(args.start, args.end, args.profile, args.region, runner)
    card = card_from_groups(groups)
    sys.stdout.write(format_card(card, args.start, args.end) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
