"""Label the batches with Claude Code in headless mode, one fresh session per batch.

  python run.py input/KAP --max-batches 2     # short trial
  python run.py input/KAP --parallel 2        # main run

Port of FinTreX llm-etiket calistir.py with English identifiers. Each batch: `claude -p` with KURALLAR.md
as the whole system prompt, no tools, no MCP, the batch on stdin. The task line and the retry message
are the FinTreX Turkish strings verbatim, so the model gets exactly the same prompt as for the news. The answer is validated (every item once, schema,
only the 95 codes); a failed answer is retried with the errors shown, a usage limit is waited out.
Finished batches are skipped, so the script can be stopped (Ctrl+C or a file named STOP in this folder)
and started again at any time.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "tools"))
from common import OUTPUT, ROOT, RULES, rules_version, validate  # noqa: E402

TASK = ("Standart girdideki haberleri sistem istemindeki kurallara göre etiketle. "
        "Her haber için tek satır JSON yaz, başka hiçbir şey yazma.")
RETRY = "\n\nÖNCEKİ DENEMEN REDDEDİLDİ, şu hataları düzelt ve TÜM haberleri yeniden yaz:\n- "
LIMIT_HINTS = ("usage limit", "limit reached", "hit your limit", "rate limit", "rate_limit", "overloaded",
               "resets", "429", "529")
LOG = ROOT / "run.log"
lock = threading.Lock()


def claude_path():
    w = shutil.which("claude")
    if not w:
        sys.exit("claude command not found (is Claude Code installed?)")
    exe = Path(w).parent / "node_modules/@anthropic-ai/claude-code/bin/claude.exe"
    return str(exe if exe.exists() else w)


def write_log(**fields):
    fields = {"time": datetime.now().isoformat(timespec="seconds"), **fields}
    with lock, open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(fields, ensure_ascii=False) + "\n")


def should_stop():
    return (ROOT / "STOP").exists()


def call(args, exe, batch_text, extra=""):
    cmd = [exe, "-p", TASK + extra, "--system-prompt-file", str(RULES), "--tools", "", "--strict-mcp-config",
           "--model", args.model, "--output-format", "json", "--no-session-persistence"]
    with tempfile.TemporaryDirectory(prefix="kap-label-") as empty:  # empty cwd: no CLAUDE.md picked up
        p = subprocess.run(cmd, input=batch_text.encode("utf-8"), capture_output=True, cwd=empty,
                           timeout=args.timeout)
    out = p.stdout.decode("utf-8", "replace")
    err = p.stderr.decode("utf-8", "replace")
    try:
        js = json.loads(out)
    except json.JSONDecodeError:
        js = None
    return p.returncode, js, out, err


def process_batch(args, exe, md):
    batch_set = md.parent.name
    target = OUTPUT / batch_set / (md.stem + ".jsonl")
    if target.exists():
        return "skipped"
    index = json.loads(md.with_suffix(".json").read_text(encoding="utf-8"))
    expected = [r["n"] for r in index]
    batch_text = md.read_text(encoding="utf-8")
    extra, attempt = "", 0
    while not should_stop():
        t0 = time.time()
        try:
            code, js, out, err = call(args, exe, batch_text, extra)
        except subprocess.TimeoutExpired:
            code, js, out, err = -1, None, "", "timeout"
        secs = round(time.time() - t0, 1)
        answer = (js or {}).get("result") or ""
        failed = code != 0 or js is None or js.get("is_error")
        if failed:
            raw = (answer + " " + out[-500:] + " " + err[-500:]).lower()
            if any(k in raw for k in LIMIT_HINTS):
                write_log(batch=f"{batch_set}/{md.stem}", status="waiting_for_limit", secs=secs,
                          message=(answer or err or out)[-300:])
                print(f"[{datetime.now():%H:%M}] {batch_set}/{md.stem}: limit/overload, waiting {args.wait // 60} min",
                      flush=True)
                for _ in range(args.wait // 10):
                    if should_stop():
                        return "stopped"
                    time.sleep(10)
                continue
            attempt += 1
            write_log(batch=f"{batch_set}/{md.stem}", status="call_error", attempt=attempt, code=code,
                      message=(answer or err or out)[-300:])
            if attempt >= args.attempts:
                break
            time.sleep(30)
            continue
        records, errors = validate(answer, expected)
        usage = js.get("usage") or {}
        if not errors:
            target.parent.mkdir(parents=True, exist_ok=True)
            rid = {i["n"]: i["record_id"] for i in index}
            lines = [json.dumps({**r, "record_id": rid[r["n"]]}, ensure_ascii=False)
                     for r in sorted(records, key=lambda r: expected.index(r["n"]))]
            tmp = target.with_suffix(".tmp")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tmp.replace(target)
            write_log(batch=f"{batch_set}/{md.stem}", status="done", items=len(expected), secs=secs,
                      attempt=attempt + 1, model=args.model, rules=rules_version(),
                      input_tokens=usage.get("input_tokens"), cache_read=usage.get("cache_read_input_tokens"),
                      cache_write=usage.get("cache_creation_input_tokens"), output_tokens=usage.get("output_tokens"),
                      cost_usd=js.get("total_cost_usd"))
            print(f"[{datetime.now():%H:%M}] {batch_set}/{md.stem}: {len(expected)} items, {secs}s", flush=True)
            return "done"
        attempt += 1
        write_log(batch=f"{batch_set}/{md.stem}", status="invalid_output", attempt=attempt, errors=errors[:10])
        if attempt >= args.attempts:
            break
        extra = RETRY + "\n- ".join(errors[:15])
    if should_stop():
        return "stopped"
    (OUTPUT / batch_set).mkdir(parents=True, exist_ok=True)
    (OUTPUT / batch_set / (md.stem + ".error.txt")).write_text(
        f"No valid output in {args.attempts} attempts; see run.log.\n", encoding="utf-8")
    print(f"[{datetime.now():%H:%M}] {batch_set}/{md.stem}: FAILED, skipped", flush=True)
    return "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", help="e.g. input/KAP")
    ap.add_argument("--model", default="claude-sonnet-5-5", help="same model as the FinTreX news labels; keep it")
    ap.add_argument("--parallel", type=int, default=1, help="batches at the same time")
    ap.add_argument("--wait", type=int, default=900, help="seconds to wait when the usage limit is hit")
    ap.add_argument("--attempts", type=int, default=3, help="max attempts on invalid output")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds for a single call")
    ap.add_argument("--max-batches", type=int, default=0, help="stop after this many batches (0 = all)")
    args = ap.parse_args()
    exe = claude_path()
    jobs = []
    for k in args.folders:
        folder = (ROOT / k) if not Path(k).is_absolute() else Path(k)
        jobs += [md for md in sorted(folder.glob("*.md"))
                 if not (OUTPUT / folder.name / (md.stem + ".jsonl")).exists()
                 and not (OUTPUT / folder.name / (md.stem + ".error.txt")).exists()]
    if args.max_batches:
        jobs = jobs[:args.max_batches]
    print(f"{len(jobs)} batches pending, model={args.model}, parallel={args.parallel}, rules={rules_version()}",
          flush=True)
    counts = {}
    with ThreadPoolExecutor(args.parallel) as pool:
        for result in pool.map(lambda md: "stopped" if should_stop() else process_batch(args, exe, md), jobs):
            counts[result] = counts.get(result, 0) + 1
    print("finished:", counts, flush=True)


if __name__ == "__main__":
    main()
