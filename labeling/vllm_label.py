"""Label (item, company) batches with an open model served by vLLM on a GPU machine (e.g. AWS g5.xlarge).

  python labeling/vllm_label.py input/KAP --model Qwen/Qwen2.5-14B-Instruct-AWQ
  python labeling/vllm_label.py input/KAP --model ... --limit-batches 130    # only the first 130 batches

Same instructions (PROMPT.md) and same batch files as labeling/run.py, but one item per request, so the
model only ever writes one JSON line. Output has the same format as run.py's, in
labeling/output_<model-tag>/<set>/NNNNNN.jsonl, so labeling/tools/agreement.py can compare the two.
Finished batches are skipped, so the script can be stopped and started again.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "tools"))
from common import CONFIDENCES, LABELS, PROMPT, ROOT, validate  # noqa: E402

BLOCK_RE = re.compile(r"(?ms)^=== (n\d+) ===\n(.*?)(?=^=== n\d+ ===\n|\Z)")
SCHEMA = {
    "type": "object",
    "properties": {
        "n": {"type": "string"},
        "label": {"type": "string", "enum": sorted(LABELS)},
        "confidence": {"type": "string", "enum": sorted(CONFIDENCES)},
        "reason": {"type": "string", "maxLength": 120},
    },
    "required": ["n", "label", "confidence", "reason"],
    "additionalProperties": False,
}


def sampling_params(max_tokens):
    """Greedy decoding constrained to SCHEMA; the structured-output API was renamed across vLLM versions."""
    from vllm import SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=0, max_tokens=max_tokens, structured_outputs=StructuredOutputsParams(json=SCHEMA))
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=0, max_tokens=max_tokens, guided_decoding=GuidedDecodingParams(json=SCHEMA))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="batch folder under labeling/, e.g. input/KAP")
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--limit-batches", type=int, default=0, help="only the first N batches (0 = all)")
    ap.add_argument("--chunk", type=int, default=50, help="batches sent to vLLM at once")
    args = ap.parse_args()

    from vllm import LLM

    folder = ROOT / args.folder
    tag = re.sub(r"[^A-Za-z0-9.]+", "-", args.model.split("/")[-1]).strip("-").lower()
    out_dir = ROOT / f"output_{tag}" / folder.name
    out_dir.mkdir(parents=True, exist_ok=True)
    batches = sorted(folder.glob("*.md"))
    if args.limit_batches:
        batches = batches[:args.limit_batches]
    todo = [md for md in batches if not (out_dir / (md.stem + ".jsonl")).exists()]
    print(f"{len(todo)} of {len(batches)} batches pending -> {out_dir}", flush=True)
    if not todo:
        return

    system = PROMPT.read_text(encoding="utf-8")
    llm = LLM(model=args.model, max_model_len=args.max_model_len, enable_prefix_caching=True)
    params = sampling_params(max_tokens=200)

    for start in range(0, len(todo), args.chunk):
        chunk = todo[start:start + args.chunk]
        jobs, conversations = [], []
        for md in chunk:
            index = json.loads(md.with_suffix(".json").read_text(encoding="utf-8"))
            blocks = dict(BLOCK_RE.findall(md.read_text(encoding="utf-8")))
            for item in index:
                jobs.append((md, item))
                conversations.append([{"role": "system", "content": system},
                                      {"role": "user", "content": f"=== {item['n']} ===\n{blocks[item['n']].rstrip()}\n"}])
        outputs = llm.chat(conversations, params, use_tqdm=True)
        results = {md: [] for md in chunk}
        failed = 0
        for (md, item), out in zip(jobs, outputs):
            records, errors = validate(out.outputs[0].text, [item["n"]])
            if errors:
                failed += 1
                r = {"n": item["n"], "label": "neutral", "confidence": "low", "reason": "invalid model output",
                     "invalid": True}
            else:
                r = records[0]
            results[md].append({**r, "record_id": item["record_id"], "company": item["company"]})
        for md, rows in results.items():
            (out_dir / (md.stem + ".jsonl")).write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"batches {start + len(chunk)}/{len(todo)} done, invalid outputs in this chunk: {failed}", flush=True)
    (out_dir.parent / "MODEL.txt").write_text(args.model + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
