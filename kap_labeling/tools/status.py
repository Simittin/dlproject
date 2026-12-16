"""Progress per batch set and throughput from run.log.

  python tools/status.py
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
        done = len(list(out.glob("*.jsonl"))) if out.exists() else 0
        failed = len(list(out.glob("*.error.txt"))) if out.exists() else 0
        print(f"{batch_set.name:>5}: {done}/{total} batches done ({100 * done / max(1, total):.1f}%), failed {failed}")
    log = ROOT / "run.log"
    if not log.exists():
        return
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = [e for e in entries if e["status"] == "done"]
    print(f"\nlog: {Counter(e['status'] for e in entries)}")
    if not done:
        return
    items = sum(e["items"] for e in done)
    tokens = sum((e.get("input_tokens") or 0) + (e.get("cache_read") or 0) + (e.get("cache_write") or 0) for e in done)
    usd = sum(e.get("cost_usd") or 0 for e in done)
    print(f"total {items} items, {tokens / 1e6:.1f} M input tokens, ~${usd:.0f} if paid via API (not charged on a subscription)")
    now = datetime.now()
    for hours in (1, 5, 24):
        recent = [e for e in done if datetime.fromisoformat(e["time"]) > now - timedelta(hours=hours)]
        print(f"last {hours:>2} h: {sum(e['items'] for e in recent)} items")
    limits = [e for e in entries if e["status"] == "waiting_for_limit"]
    if limits:
        print(f"last limit wait: {limits[-1]['time']} | {limits[-1].get('message', '')[:120]}")


if __name__ == "__main__":
    main()
