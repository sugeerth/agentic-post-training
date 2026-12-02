"""Run viewer: one web page that shows a run's before/after verdict, every held-out problem, the training curves
and the agents' message log.

  rung ui runs/<run>            writes docs/results.html + docs/results.json (served by GitHub Pages)
  rung ui runs/<run> --out DIR  writes them somewhere else; serve the folder with `python3 -m http.server`

The page (page.html) only reads results.json, so a new run updates the viewer without touching the page.
"""
from __future__ import annotations

import json
from pathlib import Path

from rung.evals import compare_run

PAGE = Path(__file__).with_name("page.html")
WRAP = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        "<style>body{{margin:0;font:14px system-ui,sans-serif}}[hidden]{{display:none!important}}</style>\n"
        "</head>\n<body>\n{page}</body>\n</html>\n")


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def data(run: Path) -> dict:
    """Everything the page shows, from the files `rung train` wrote."""
    res = json.loads((run / "results.json").read_text())
    before = json.loads((run / "eval_before.json").read_text())
    after = json.loads((run / "eval_after.json").read_text())
    msgs, steps = _lines(run / "messages.jsonl"), _lines(run / "steps.jsonl")
    t0 = msgs[0]["ts"] if msgs else 0
    levels = sorted({r["level"] for r in before["records"]})
    return {
        "run": run.name, "model": res["model"].split("/")[-1], "backend": res.get("backend", "mlx"),
        "steps": res["steps"], "minutes": round((msgs[-1]["ts"] - t0) / 60, 1) if msgs else None,
        "compare": compare_run(run), "levels": levels,
        "summary": {"before": before["summary"], "after": after["summary"]},
        "problems": [{"level": b["level"], "question": b["question"], "answer": b["answer"],
                      "before": b["text"].strip(), "before_ok": b["reward"] == 1.0, "before_calls": b["calls"],
                      "after": a["text"].strip(), "after_ok": a["reward"] == 1.0, "after_calls": a["calls"]}
                     for b, a in zip(before["records"], after["records"], strict=True)],
        "training": [{"reward": round(s["reward"], 4), "informative": s.get("informative_groups", 0),
                      "groups": s.get("groups", 0), "p": [s["p"][str(lv)] for lv in levels]} for s in steps],
        "messages": [{"t": round(m["ts"] - t0, 1), "from": m["sender"], "to": m["receiver"], "text": m["text"]}
                     for m in msgs],
    }


def build(run: Path, out: Path = Path("docs")) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(data(run), separators=(",", ":")) + "\n")
    page = out / "results.html"
    page.write_text(WRAP.format(page=PAGE.read_text()))
    return page
