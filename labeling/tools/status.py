"""Progress per batch set, label distribution so far, and throughput from run.log.

  python labeling/tools/status.py
"""
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import INPUT, OUTPUT, ROOT  # noqa: E402


def main():
    for batch_set in sorted(p for p in INPUT.iterdir() if p.is_dir()) if INPUT.exists() else []:
        total = len(list(batch_set.glob("*.md")))
        out = OUTPUT / batch_set.name
        done = sorted(out.glob("*.jsonl")) if out.exists() else []
        failed = len(list(out.glob("*.error.txt"))) if out.exists() else 0
        labels = Counter((r["label"], r["confidence"]) for f in done
                         for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()))
        print(f"{batch_set.name:>5}: {len(done)}/{total} batches done ({100 * len(done) / max(1, total):.1f}%), "
              f"failed {failed}")
        for lab in ("positive", "negative", "neutral"):
            row = {c: labels[(lab, c)] for c in ("high", "medium", "low")}
            print(f"       {lab:<8} {sum(row.values()):>6}  {row}")
    log = ROOT / "run.log"
    if not log.exists():
        return
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = [e for e in entries if e["status"] == "done"]
    print(f"\nlog: {Counter(e['status'] for e in entries)}")
    if not done:
        return
    now = datetime.now()
    for hours in (1, 5, 24):
        recent = [e for e in done if datetime.fromisoformat(e["time"]) > now - timedelta(hours=hours)]
        print(f"last {hours:>2} h: {sum(e['items'] for e in recent)} items")
    limits = [e for e in entries if e["status"] == "waiting_for_limit"]
    if limits:
        print(f"last limit wait: {limits[-1]['time']} | {limits[-1].get('message', '')[:120]}")


if __name__ == "__main__":
    main()
