"""Render Integrated-Gradients word attributions (from kaggle/explain) as HTML, a paper figure and a table.

  python scripts/render_attributions.py --attr results/attributions_berturk.json --out results/attributions_berturk \
      --figure kap:1617478|THYAO kap:1603738|ALBRK kap:1616476|LOGO

Diverging colors: blue = pushes towards positive, red = towards negative, light gray midpoint; the color is the
word's background, the text stays in the text ink. Scores are scaled per example by its largest |score|.
"""
import argparse
import html
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POS, NEG, MID, INK, INK_2 = (0x25, 0x7d, 0xe0), (0xec, 0x46, 0x47), (0xef, 0xef, 0xef), "#191919", "#666666"
LABEL = {1: "positive", 0: "negative"}


def color(score, scale):
    t = max(-1.0, min(1.0, score / scale)) if scale else 0.0
    end = POS if t > 0 else NEG
    t = abs(t) ** 0.8
    return tuple(round(m + (e - m) * t) for m, e in zip(MID, end))


def hexc(rgb):
    return "#%02x%02x%02x" % rgb


def header(ex):
    return (f"{ex['company']} · {ex['title']} · LLM label: {LABEL[ex['label']]} · "
            f"model: {LABEL[ex['pred']]} (p(positive) = {ex['p_pos']:.2f})")


def to_html(examples, path):
    parts = ["<!DOCTYPE html><meta charset='utf-8'><title>BERTurk word attributions</title>",
             "<style>body{font:15px/1.9 system-ui,sans-serif;color:#191919;max-width:960px;margin:24px auto;padding:0 16px}"
             "h2{font-size:15px;margin:28px 0 4px}.m{color:#666;font-size:13px}span.w{padding:1px 2px;border-radius:3px}"
             ".key span{display:inline-block;padding:0 8px;margin-right:6px;border-radius:3px}</style>",
             "<h1 style='font-size:18px'>BERTurk (KAP + news): Integrated-Gradients word attributions</h1>",
             f"<p class='key'><span style='background:{hexc(color(1, 1))}'>towards positive</span>"
             f"<span style='background:{hexc(MID)}'>neutral</span>"
             f"<span style='background:{hexc(color(-1, 1))}'>towards negative</span>"
             "<span class='m'>Scaled per example; hover a word for its score.</span></p>"]
    for ex in examples:
        scale = max(abs(w["score"]) for w in ex["words"]) or 1
        parts.append(f"<h2>{html.escape(ex['id'])}</h2><div class='m'>{html.escape(header(ex))} · "
                     f"completeness gap {ex['completeness_gap']}</div><p>")
        for w in ex["words"]:
            bg = hexc(color(w["score"], scale))
            parts.append(f"<span class='w' style='background:{bg}' title='{w['score']:+.3f}'>{html.escape(w['word'])}</span> ")
        parts.append("</p>")
    open(path, "w", encoding="utf-8").write("".join(parts))


def body_words(words):
    """Company-name segment (the model's first input), a '|' separator, then the text without the
    'KAP bildirimi: ... Bildirimi yapan: ... (CODE)' template lines."""
    company = [w for w in words if w["segment"] == 0]
    ws = [w for w in words if w["segment"] == 1] or words
    texts = [w["word"] for w in ws]
    if "yapan" in texts:
        start = texts.index("yapan")
        close = next((i for i in range(start, len(texts)) if texts[i] == ")"), None)
        if close is not None:
            ws = ws[close + 1:]
    return company + [{"word": "|", "score": 0.0, "segment": 0}] + ws if company else ws


def to_png(examples, path, max_words):
    fig = plt.figure(figsize=(7.16, 1.6 * len(examples) + 0.6), dpi=300)
    renderer = fig.canvas.get_renderer()
    width_px = fig.get_figwidth() * fig.dpi
    y, line_h, pad = 0.99, 0.16 / fig.get_figheight(), 12
    for ex in examples:
        scale = max(abs(w["score"]) for w in ex["words"]) or 1
        fig.text(0.01, y, header(ex), fontsize=7, color=INK_2, va="top")
        y -= line_h * 1.15
        x = 0.01
        words = body_words(ex["words"])
        for w in words[:max_words]:
            t = fig.text(x, y, w["word"], fontsize=7.5, color=INK, va="top",
                         bbox=dict(boxstyle="round,pad=0.15", fc=hexc(color(w["score"], scale)), ec="none"))
            wd = (t.get_window_extent(renderer).width + pad) / width_px
            if x + wd > 0.99:
                t.remove()
                x, y = 0.01, y - line_h
                t = fig.text(x, y, w["word"], fontsize=7.5, color=INK, va="top",
                             bbox=dict(boxstyle="round,pad=0.15", fc=hexc(color(w["score"], scale)), ec="none"))
            x += wd
        if len(words) > max_words:
            fig.text(x, y, "…", fontsize=7.5, color=INK_2, va="top")
        y -= line_h * 1.6
    keys = [("towards negative", color(-1, 1)), ("neutral", MID), ("towards positive", color(1, 1))]
    x = 0.01
    for name, c in keys:
        t = fig.text(x, y, name, fontsize=7, color=INK, va="top", bbox=dict(boxstyle="round,pad=0.2", fc=hexc(c), ec="none"))
        x += (t.get_window_extent(renderer).width + 16) / width_px
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.05)


def to_md(examples, path, k=6):
    lines = ["# BERTurk word attributions (Integrated Gradients)", "",
             "Top words by attribution towards positive (+) and negative (−); scores in logit units.", "",
             "| Example | LLM label | p(positive) | top + words | top − words |", "|---|---|---|---|---|"]
    for ex in examples:
        ws = sorted(ex["words"], key=lambda w: w["score"])
        neg = ", ".join(f"{w['word']} ({w['score']:+.2f})" for w in ws[:k] if w["score"] < 0)
        pos = ", ".join(f"{w['word']} ({w['score']:+.2f})" for w in ws[::-1][:k] if w["score"] > 0)
        lines.append(f"| {ex['company']} · {ex['title']} | {LABEL[ex['label']]} | {ex['p_pos']:.2f} | {pos} | {neg} |")
    open(path, "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attr", required=True)
    ap.add_argument("--out", required=True, help="output path prefix")
    ap.add_argument("--figure", nargs="*", default=[], help="example ids for the paper figure")
    ap.add_argument("--max-words", type=int, default=45)
    args = ap.parse_args()
    examples = json.load(open(args.attr, encoding="utf-8"))
    to_html(examples, args.out + ".html")
    to_md(examples, args.out + ".md")
    chosen = [e for e in examples if e["id"] in args.figure] or examples[:3]
    to_png(chosen, args.out + ".png", args.max_words)
    print(f"-> {args.out}.html / .md / .png")


if __name__ == "__main__":
    main()
