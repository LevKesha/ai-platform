"""Development story data after the December 28 extension."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "olympus" / "console-data.js"
ENGINE = ROOT / "olympus" / "devstory.js"

NEW_BEATS = (
    (
        "I built up CV×Jobs.",
        "I improved CV×Jobs to make matching jobs and preparing tailored CVs easier.",
    ),
    (
        "I took it down and built it back.",
        "I took the cluster down and kept the website and its data. Later, I rebuilt it so the portal could run independently, tried it, and preserved access to CV×Jobs.",
    ),
    (
        "I tried it and improved it.",
        "I tried CV×Jobs and made it more accurate and easier to use. I can now upload my CV directly, and the tailored CVs stay true to the original.",
    ),
)


def _story() -> dict:
    script = (
        "const fs = require('fs');"
        "const vm = require('vm');"
        "const ctx = { window: {} };"
        "vm.createContext(ctx);"
        "vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);"
        "process.stdout.write(JSON.stringify(ctx.window.OLYMPUS_CONSOLE.developmentStory));"
    )
    raw = subprocess.check_output(
        ["node", "-e", script, str(DATA)],
        text=True,
        encoding="utf-8",
    )
    return json.loads(raw)


def test_august_2025_frame_is_gone() -> None:
    story = _story()
    blob = DATA.read_text(encoding="utf-8") + ENGINE.read_text(encoding="utf-8")
    assert "One more day" not in blob
    assert "Then quiet" not in blob
    assert "2025 / August" not in blob
    assert "2025-08-02" not in blob
    assert [burst["label"] for burst in story["bursts"]] == [
        "Jun '25",
        "Mar '26",
        "Jun",
        "Sep–Oct",
        "Nov",
        "Dec",
    ]
    s3 = next(node for node in story["nodes"] if node["id"] == "s3")
    assert s3["burst"] == 1
    assert story["scenes"][1]["date"] == "2026 / March"
    assert story["scenes"][1]["shown"] == [0, 1]
    assert "story.bursts[1].start" in ENGINE.read_text(encoding="utf-8")
    assert "story.bursts[2].start" not in ENGINE.read_text(encoding="utf-8")


def test_nine_scenes_end_on_28_december() -> None:
    story = _story()
    assert len(story["scenes"]) == 9
    assert story["timeline"]["end"] == "2026-12-31"
    last = story["scenes"][-1]
    assert last["date"] == "2026 / Dec 28"
    assert last["captions"] == ["Better CV tailoring."]
    assert last["proof"] == "Easier uploads. Faithful edits."
    assert last["activeIds"] == ["cvjobs"]
    down = story["scenes"][6]
    assert down["down"] is True
    assert "eks" not in down["shownIds"]
    assert "rds" in down["shownIds"]
    assert any(node["id"] == "cvjobs" for node in story["nodes"])
    assert ["eks", "cvjobs"] in story["edges"]


def test_new_beats_are_verbatim_and_cta_moves() -> None:
    story = _story()
    titles = [beat["title"] for beat in story["beats"]]
    assert titles[-3:] == [item[0] for item in NEW_BEATS]
    for beat, (title, body) in zip(story["beats"][-3:], NEW_BEATS):
        assert beat["title"] == title
        assert beat["body"] == body
    assert story["beats"][4].get("cta") is not True
    assert story["beats"][-1]["cta"] is True
    assert story["endLines"] == ["Now it runs on my terms.", "Then I let it sleep."]


def test_finops_card_is_november_window() -> None:
    story = _story()
    blob = DATA.read_text(encoding="utf-8")
    assert "600.05" not in blob
    assert "103.69" not in blob
    assert "148–189" not in blob
    assert story["costHeading"] == "What it cost, Nov 2025 – Nov 2026"
    assert story["costText"] == (
        "$912.93 + $159.90 tax on AWS. "
        "$3.72–$4.75 an hour, tax included. Bedrock, the AI bill: $24.57. "
        "December follows after the Dec 31 read."
    )
    assert not story["costText"].startswith("Nov 2025")
    assert "226–288 hours" in story["builtText"]
    assert [(row["name"], row["amount"]) for row in story["services"]] == [
        ("EKS", 321.62),
        ("EC2", 214.17),
        ("ELB", 126.97),
        ("WAF", 81.63),
        ("RDS", 58.87),
        ("Bedrock", 24.57),
    ]


def test_each_scene_lights_one_timeline_period() -> None:
    story = _story()
    engine = ENGINE.read_text(encoding="utf-8")
    periods = [scene["period"] for scene in story["scenes"]]
    assert periods == [0, 1, 2, 3, 3, 4, 4, 5, 5]
    assert [story["bursts"][period]["label"] for period in periods] == [
        "Jun '25",
        "Mar '26",
        "Jun",
        "Sep–Oct",
        "Sep–Oct",
        "Nov",
        "Nov",
        "Dec",
        "Dec",
    ]
    for scene in story["scenes"]:
        lit = [index for index in scene["shown"] if index == scene["period"]]
        assert lit == [scene["period"]]
    assert "burst === scene.period" in engine
    assert "var activeLabel = scene.period;" in engine
    assert "node.burst > activeLabel" not in engine


def test_first_run_ignores_hover_and_rests_on_frame_one() -> None:
    engine = ENGINE.read_text(encoding="utf-8")
    assert "pointerenter" not in engine
    assert "reasons.hover" not in engine
    assert "sceneIndex = (sceneIndex + 1) % story.scenes.length" not in engine
    assert "function restOnFirstFrame()" in engine
    raw = subprocess.check_output(
        ["node", str(ROOT / "scripts" / "tests" / "devstory_runtime.cjs")],
        text=True,
        encoding="utf-8",
        stderr=subprocess.STDOUT,
    )
    assert "ok hover does not pause first run" in raw
    assert "ok run rests on frame 1 with Play" in raw
    assert "ok pause and skip during first run" in raw
    assert "ok reduced motion unchanged" in raw
    assert "ok headline visible at narrow width" in raw
    engine = ENGINE.read_text(encoding="utf-8")
    assert "if (scene.headline) {" in engine
    assert "if (scene.headline && mobile) capY = 536;" in engine
    css = (ROOT / "olympus" / "styles.css").read_text(encoding="utf-8")
    assert ".ds-ctrl.is-rest" in css
    assert "data-rest" in engine
