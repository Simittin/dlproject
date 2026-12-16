"""Turn KAP disclosures into (disclosure, company) labeling batches for labeling/run.py.

  python scripts/prepare_kap.py --kap C:/Users/Melih/Desktop/kapdata --out labeling/input/KAP

Keeps only disclosure types that carry company news (see KEEP), published in [--start, --end) (the
proposal's period, 1 Jan 2023 – 1 Jul 2026), and makes one item per tracked company named in the
disclosure (its filer or a related stock among the 95). Writes per batch NNNNNN.md (the `=== nXX ===`
blocks the labeler reads) and NNNNNN.json (n -> record id, company). Also writes kap_selected.jsonl next
to the batch folder: one line per item, with the exact text given to the labeler (the classifier is later
trained on the same text). The disclosure text stays Turkish.
"""
import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling" / "tools"))
from common import STOCKS  # noqa: E402

# Disclosure titles kept. Everything else (circuit breakers, debt-instrument issues, warrants,
# forms, responsibility statements, governance reports ...) is routine and carries no direction.
KEEP = {
    "Özel Durum Açıklaması (Genel)",
    "Finansal Rapor",
    "Payların Geri Alınmasına İlişkin Bildirim",
    "Kredi Derecelendirmesi",
    "Kar Payı Dağıtım İşlemlerine İlişkin Bildirim",
    "Kar Payı Avansı Ödemesi İşlemlerine İlişkin Bildirim",
    "Kar Dağıtım Politikası",
    "Pay Alım Satım Bildirimi",
    "Sermaye Artırımı - Azaltımı İşlemlerine İlişkin Bildirim",
    "Yeni İş İlişkisi",
    "Finansal Duran Varlık Edinimi",
    "Finansal Duran Varlık Satışı",
    "Maddi Duran Varlık Alımı",
    "Maddi Duran Varlık Satımı",
    "Geleceğe Dönük Değerlendirmeler",
    "Birleşme İşlemlerine İlişkin Bildirim",
    "Bölünme İşlemlerine İlişkin Bildirim",
    "İhale Süreci / Sonucu",
    "Ortaklık Aleyhine Dava Açılması veya Davaya İlişkin Gelişmeler",
    "Haber ve Söylentilere İlişkin Açıklama",
    "Faaliyetlerin Kısmen veya Tamamen Durdurulması ya da İmkansız Hale Gelmesi",
    "Pay Alım Teklifi Yoluyla Pay Toplanmasına İlişkin Bildirim",
    "Toptan Alış Satış İşlemi Bildirimi",
    "Finansal Tablo ve-veya Dipnot Değişikliği",
    "Geri Alınan Payların Elden Çıkarılması",
    "Sermaye Piyasası Kurulu Tedbir Kararı",
}

# Field labels that are form metadata (is it an update / correction / delayed, previous date, summary dup)
META_LABELS = ("Güncelleme mi", "Düzeltme mi", "Ertelenmiş Bir Açıklama", "Daha Önce Yapılan Açıklamanın Tarihi",
               "Özet Bilgi")
# Legal boilerplate sentences removed from the text
BOILERPLATE = [
    r"Kamuoyunun bilgisine saygıyla sunulur\.?",
    r"Kamuoyuna saygıyla duyurulur\.?",
    r"İşbu kamuya açıklama metninin Türkçe ve İngilizce versiyonları arasında herhangi bir farklılık olması "
    r"halinde,? Türkçe versiyon esas alınacaktır\.?",
    r"Bildirimlerin MKK tarafından KAP'a aktarılarak kamuya duyurulmuş olması,? içeriğinin MKK tarafından "
    r"incelendiği,? teyit ya da tekeffül edildiği anlamına gelmez\.?",
    r"Yukarıdaki açıklamalarımızın,? Sermaye Piyasası Kurulu'nun .{0,80}?Tebliği'nde yer alan esaslara uygun "
    r"olduğunu,? bu konuda tarafımıza ulaşan bilgileri tam olarak yansıttığını.{0,400}?beyan ederiz\.?",
]
BOILERPLATE_RE = re.compile("|".join(BOILERPLATE), re.S)

# Income-statement lines summarised for Finansal Rapor: (Turkish line name, concepts tried in order, label regex fallback)
FR_LINES = [
    ("Hasılat", ["ifrs-full_Revenue"], None),
    ("Net faiz geliri", [], r"NET FA[İI]Z GEL[İI]R"),
    ("Brüt kâr", ["ifrs-full_GrossProfit"], None),
    ("Esas faaliyet kârı", ["ifrs-full_ProfitLossFromOperatingActivities"], None),
    ("Net dönem kârı (ana ortaklık)", ["ifrs-full_ProfitLossAttributableToOwnersOfParent"], None),
    ("Net dönem kârı", ["ifrs-full_ProfitLoss"], r"(NET DÖNEM KAR|DÖNEM NET KAR)"),
]
CURRENT, PREVIOUS = "Cari Dönem", "Önceki Dönem"

MAX_TEXT = 6000         # per disclosure
MAX_ATTACHMENT = 2500   # attachment text appended when the page itself says little
SHORT_BODY = 600        # below this the first readable attachment is appended


def clean(s):
    s = BOILERPLATE_RE.sub("", s or "")
    return " ".join(s.split())


def fields_text(r):
    lines = []
    for f in r.get("fields") or []:
        label = (f.get("label") or "").strip()
        if not label or any(m in label for m in META_LABELS):
            continue
        v = clean(str(f.get("value") or ""))
        if v in ("", "-", "[]", "Hayır", "Hayır (No)"):
            continue
        lines.append(f"{label}: {v}")
    return "\n".join(lines)


def attachment_text(r, limit):
    parts, left = [], limit
    for a in r.get("attachments") or []:
        if a.get("file_type") in ("skipped", "unsupported", "error") or not a.get("text"):
            continue
        t = clean(re.sub(r"\[Page \d+\]", " ", a["text"]))
        if not t:
            continue
        t = t[:left]
        parts.append(f"[Ek: {a.get('file_name')}] {t}")
        left -= len(t)
        if left <= 200:
            break
    return "\n".join(parts)


def fmt(v, unit):
    unit = {"1.000 TL": "bin TL", "1.000.000 TL": "milyon TL"}.get(unit, unit)
    return f"{v:,.0f}".replace(",", ".") + f" {unit}"


def fr_summary(r):
    """Short Turkish summary of the income statement: current vs same period last year."""
    found = {}
    unit, period = "", ""
    for s in r.get("financial_statements") or []:
        name = s.get("statement") or ""
        if not ("Kar veya Zarar" in name or name == "Gelir Tablosu"):
            continue
        unit = unit or s.get("currency") or ""
        for it in s.get("items") or []:
            if it.get("member") is not None or it.get("value") is None:
                continue
            pl = it.get("period_label")
            if pl not in (CURRENT, PREVIOUS):
                continue
            if pl == CURRENT and not period:
                period = f"{it.get('period_start')} – {it.get('period_end')}"
            for line_name, concepts, pattern in FR_LINES:
                if it.get("concept") in concepts or (pattern and re.search(pattern, (it.get("label") or "").upper())):
                    found.setdefault(line_name, {}).setdefault(pl, it["value"])
    lines = []
    for line_name, _, _ in FR_LINES:
        d = found.get(line_name) or {}
        if CURRENT not in d:
            continue
        if line_name == "Net dönem kârı" and "Net dönem kârı (ana ortaklık)" in found:
            continue
        cur, prev = d[CURRENT], d.get(PREVIOUS)
        s = f"{line_name}: {fmt(cur, unit)}"
        if prev is not None:
            s += f" (önceki yılın aynı dönemi: {fmt(prev, unit)}"
            if prev < 0 and cur < 0:
                s += f", zarar %{abs(cur - prev) / abs(prev) * 100:.0f} {'büyüdü' if cur < prev else 'küçüldü'}"
            elif prev and (cur > 0) == (prev > 0):
                s += f", değişim %{(cur - prev) / abs(prev) * 100:+.0f}"
            elif prev and cur * prev < 0:
                s += ", zarardan kâra geçiş" if cur > 0 else ", kârdan zarara geçiş"
            s += ")"
        lines.append(s)
    if not lines:
        return ""
    return f"Finansal sonuçlar, dönem {period}:\n" + "\n".join(lines)


def stock_codes(r):
    codes = []
    for field in (r.get("stock_code"), r.get("related_stocks")):
        for k in re.split(r"[,\s]+", field or ""):
            if k and k not in codes:
                codes.append(k)
    return codes


def build_text(r):
    title = r["title"].strip()
    head = [f"KAP bildirimi: {title}",
            f"Bildirimi yapan: {r.get('company_title') or '?'} ({', '.join(stock_codes(r)) or '?'})"]
    summary = clean(r.get("summary") or "")
    if summary and summary != title:
        head.append(f"Özet: {summary}")
    if title == "Finansal Rapor":
        body = fr_summary(r)
    else:
        body = fields_text(r) or clean(r.get("text") or "")[:3000]
        if len(body) < SHORT_BODY:
            att = attachment_text(r, MAX_ATTACHMENT)
            if att:
                body = (body + "\n" + att).strip()
    text = "\n".join(head) + ("\n\n" + body if body else "")
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + f"\n[... metin {len(text)} karakterdi, {MAX_TEXT} karakterde kısaltıldı]"
    return text, bool(body)


def to_utc(local):
    # KAP times are Turkish local time (UTC+3 all year since 2016)
    return (datetime.strptime(local, "%Y-%m-%d %H:%M:%S") - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kap", required=True, help="kapdata folder with the six-monthly *.jsonl files")
    ap.add_argument("--out", required=True, help="batch folder, e.g. labeling/input/KAP")
    ap.add_argument("--start", default="2023-01-01", help="first publish date, inclusive")
    ap.add_argument("--end", default="2026-07-01", help="last publish date, exclusive")
    ap.add_argument("--max-chars", type=int, default=60000, help="total text per batch")
    ap.add_argument("--max-items", type=int, default=40, help="items per batch")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if glob.glob(os.path.join(args.out, "*.md")):
        sys.exit(f"{args.out} is not empty; batches are matched to outputs by number, refusing to overwrite")

    selected, other_types, empty, no_company = [], 0, 0, 0
    for path in sorted(glob.glob(os.path.join(args.kap, "2*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if not args.start <= r["publish_date"][:10] < args.end:
                    continue
                if r["title"].strip() not in KEEP:
                    other_types += 1
                    continue
                companies = [c for c in stock_codes(r) if c in STOCKS]
                if not companies:
                    no_company += 1
                    continue
                text, has_body = build_text(r)
                if not has_body:
                    empty += 1
                    continue
                for company in companies:
                    selected.append({"record_id": f"kap:{r['disclosure_index']}", "company": company,
                                     "published_at": to_utc(r["publish_date"]), "title": r["title"].strip(),
                                     "stock_codes": stock_codes(r), "url": r.get("url"),
                                     "class": r.get("disclosure_class"), "text": text})
    selected.sort(key=lambda h: (h["published_at"], h["record_id"], h["company"]))

    with open(os.path.join(os.path.dirname(os.path.abspath(args.out)), "kap_selected.jsonl"), "w", encoding="utf-8") as f:
        for h in selected:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")

    no, parts, index, size = 0, [], [], 0

    def flush():
        nonlocal no, parts, index, size
        if not index:
            return
        no += 1
        with open(os.path.join(args.out, f"{no:06d}.md"), "w", encoding="utf-8") as f:
            f.write("".join(parts))
        with open(os.path.join(args.out, f"{no:06d}.json"), "w", encoding="utf-8") as f:
            json.dump(index, f, ensure_ascii=False)
        parts, index, size = [], [], 0

    for h in selected:
        if index and (size + len(h["text"]) > args.max_chars or len(index) >= args.max_items):
            flush()
        n = f"n{len(index) + 1:02d}"
        date = h["published_at"][:16].replace("T", " ")
        parts.append(f"=== {n} ===\ncompany: {h['company']} ({STOCKS[h['company']]})\n"
                     f"source: KAP ({h['title']}) | date: {date} UTC\nurl: {h['url']}\n{h['text']}\n\n")
        index.append({"n": n, "record_id": h["record_id"], "company": h["company"], "published_at": h["published_at"],
                      "source": "KAP", "title": h["title"]})
        size += len(h["text"])
    flush()
    print(f"kept {len({h['record_id'] for h in selected})} disclosures as {len(selected)} (disclosure, company) items "
          f"in {no} batches -> {args.out} (other types dropped: {other_types}, no tracked company: {no_company}, "
          f"empty text: {empty})")


if __name__ == "__main__":
    main()
