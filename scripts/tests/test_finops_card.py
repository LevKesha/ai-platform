"""FinOps card math from mocked Cost Explorer pages. No live AWS."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "finops_card.py"


def load():
    spec = importlib.util.spec_from_file_location("finops_card", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _page(groups: list[tuple[str, str]], token: str | None = None) -> str:
    payload = {
        "ResultsByTime": [
            {
                "TimePeriod": {"Start": "2025-11-01", "End": "2025-12-01"},
                "Groups": [
                    {
                        "Keys": [name],
                        "Metrics": {"UnblendedCost": {"Amount": amount, "Unit": "USD"}},
                    }
                    for name, amount in groups
                ],
            }
        ]
    }
    if token:
        payload["NextPageToken"] = token
    return json.dumps(payload)


def test_groups_ec2_and_bedrock_and_hours() -> None:
    card = load().card_from_groups(
        {
            "Amazon Elastic Container Service for Kubernetes": Decimal("10.004"),
            "Amazon Elastic Compute Cloud - Compute": Decimal("3.333"),
            "EC2 - Other": Decimal("4.444"),
            "Amazon Elastic Load Balancing": Decimal("2.00"),
            "Amazon Relational Database Service": Decimal("1.50"),
            "AWS WAF": Decimal("1.25"),
            "Amazon Virtual Private Cloud": Decimal("0.40"),
            "Amazon Bedrock": Decimal("0.10"),
            "Claude Sonnet 4.5 (Amazon Bedrock Edition)": Decimal("1.20"),
            "Claude Sonnet 4.6 (Amazon Bedrock Edition)": Decimal("0.05"),
            "Tax": Decimal("4.00"),
            "Amazon Registrar": Decimal("15.00"),
        }
    )
    assert card["aws_ex_tax"] == Decimal("39.28")
    assert card["tax"] == Decimal("4.00")
    assert card["bedrock"] == Decimal("1.35")
    assert [row["name"] for row in card["top5"]] == [
        "Registrar",
        "EKS",
        "EC2",
        "ELB",
        "RDS",
    ]
    assert card["top5"][2]["amount"] == Decimal("7.78")
    # (39.28 + 4.00) / 4.75 = 9.11 -> 9; / 3.72 = 11.63 -> 12
    assert card["hours_low"] == 9
    assert card["hours_high"] == 12


def test_fetch_follows_next_page_and_redacts_errors() -> None:
    mod = load()
    calls: list[list[str]] = []

    def runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "--next-page-token" not in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=_page(
                    [
                        ("Amazon Elastic Container Service for Kubernetes", "8.00"),
                        ("Tax", "1.00"),
                    ],
                    token="page-2",
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=_page([("EC2 - Other", "2.50")]),
            stderr="",
        )

    groups = mod.fetch_groups(
        "2025-11-01", "2026-12-01", "Olympus-aws-toolkit", "us-east-1", runner
    )
    assert groups["Amazon Elastic Container Service for Kubernetes"] == Decimal("8.00")
    assert groups["EC2 - Other"] == Decimal("2.50")
    assert groups["Tax"] == Decimal("1.00")
    assert calls[0][:6] == ["aws", "ce", "get-cost-and-usage", "--profile", "Olympus-aws-toolkit", "--region"]
    assert "us-east-1" in calls[0]
    assert "Start=2025-11-01,End=2026-12-01" in calls[0]
    assert "--metrics" in calls[0] and "UnblendedCost" in calls[0]
    assert calls[1][-2:] == ["--next-page-token", "page-2"]

    def failing(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            255,
            stdout="",
            stderr=(
                "User: arn:aws:sts::123456789012:assumed-role/Example/session "
                "is not authorized"
            ),
        )

    try:
        mod.fetch_groups("2025-11-01", "2026-12-01", "Olympus-aws-toolkit", "us-east-1", failing)
    except SystemExit as exc:
        text = str(exc)
        assert "123456789012" not in text
        assert "arn:aws:" not in text
        assert "[arn]" in text
    else:
        raise AssertionError("failed CE call must exit")


def test_cli_prints_card_without_account_ids(capsys) -> None:
    mod = load()

    def runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=_page(
                [
                    ("Amazon Elastic Container Service for Kubernetes", "228.75"),
                    ("Amazon Elastic Compute Cloud - Compute", "70.00"),
                    ("EC2 - Other", "89.47"),
                    ("Amazon Elastic Load Balancing", "51.99"),
                    ("Amazon Relational Database Service", "44.31"),
                    ("AWS WAF", "38.41"),
                    ("Claude Sonnet 4.5 (Amazon Bedrock Edition)", "24.03"),
                    ("Tax", "103.69"),
                ]
            ),
            stderr="",
        )

    rc = mod.main(
        ["--start", "2025-11-01", "--end", "2026-12-01", "--profile", "Olympus-aws-toolkit"],
        runner=runner,
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "aws_ex_tax 546.96" in out
    assert "tax 103.69" in out
    assert "bedrock 24.03" in out
    assert "EKS 228.75" in out
    assert "EC2 159.47" in out
    assert "123456789012" not in out
    assert "arn:aws:" not in out
