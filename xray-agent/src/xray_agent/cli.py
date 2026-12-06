"""Quick integration check without the UI:  python -m xray_agent.cli image.png --modality chest"""
import argparse
from pathlib import Path

from .graph import Orchestrator


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the X-ray multi-agent pipeline on one image")
    ap.add_argument("image")
    ap.add_argument("--modality", default="auto", choices=["auto", "chest", "fracture"])
    ap.add_argument("--language", default="en", choices=["en", "ar"])
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args(argv)
    p = Path(a.image)
    report = Orchestrator(use_llm=not a.no_llm).run(p.read_bytes(), p.name, a.modality, a.language)
    print(report.to_markdown())
    print("\nTrace:", *[f"{t.node}:{t.status}({t.ms:.0f}ms)" for t in report.trace], sep="\n  ")
    return 0 if report.status != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
