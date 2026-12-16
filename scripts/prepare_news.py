"""Raw news archives -> cleaned, company-matched, deduplicated (news, company) items.

  python scripts/prepare_news.py --raw data/raw_news --out data/news

Steps (proposal: data cleaning and deduplication):
  1. Read every message of every monthly file in the *.tar.zst archives (news sites, Telegram, RSS).
     Text = article title + article text when the linked page was fetched, otherwise the message text.
     Keep items published in [--start, --end) with at least --min-chars characters.
  2. Match the 95 tracked companies by name/alias (longest alias first, matched spans masked, so
     "Vestel Beyaz Eşya" is not also counted as "Vestel") and by ticker code (case-sensitive; codes that
     are ordinary words or names, e.g. DEVA, are not matched as codes). Items with no company are dropped.
  3. Deduplicate: exact duplicates (same normalised text) and near duplicates (same company, published
     within --window-hours of the group's first item, word-shingle Jaccard >= --jaccard). The earliest item
     of a group is kept.
Writes news_items.parquet (one row per kept news item, with its companies) and funnel.json.
"""
import argparse
import hashlib
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeling" / "tools"))
from common import STOCKS  # noqa: E402

# Name aliases (matched case-insensitively, Turkish casing, on word boundaries)
ALIASES = {
    "AEFES": ["Anadolu Efes"], "AGHOL": ["Anadolu Grubu"], "AKBNK": ["Akbank"], "AKCNS": ["Akçansa"],
    "AKENR": ["Akenerji"], "AKSA": ["Aksa Akrilik"], "AKSEN": ["Aksa Enerji"], "ALARK": ["Alarko Holding"],
    "ALBRK": ["Albaraka Türk", "Albaraka"], "ALGYO": ["Alarko Gayrimenkul", "Alarko GYO"],
    "ANHYT": ["Anadolu Hayat"], "ANSGR": ["Anadolu Sigorta"], "ARCLK": ["Arçelik"],
    "ARDYZ": ["ARD Grup", "ARD Bilişim"], "ASELS": ["Aselsan"], "AYEN": ["Ayen Enerji"], "AYGAZ": ["Aygaz"],
    "BERA": ["Bera Holding"], "BIMAS": ["BİM Birleşik Mağazalar", "BİM Mağazaları"], "BRISA": ["Brisa"],
    "BRSAN": ["Borusan Birleşik Boru", "Borusan Boru", "Borusan Mannesmann"], "BRYAT": ["Borusan Yatırım"],
    "BTCIM": ["Batıçim"], "CANTE": ["Çan2 Termik"], "CCOLA": ["Coca-Cola İçecek", "Coca Cola İçecek"],
    "CEMTS": ["Çemtaş"], "CIMSA": ["Çimsa"], "CLEBI": ["Çelebi Hava", "Çelebi Havacılık"],
    "DEVA": ["Deva Holding"], "DOAS": ["Doğuş Otomotiv"], "DOHOL": ["Doğan Holding"],
    "ECILC": ["Eczacıbaşı İlaç", "EİS Eczacıbaşı"], "ECZYT": ["Eczacıbaşı Yatırım"], "EGEEN": ["Ege Endüstri"],
    "EGGUB": ["Ege Gübre"], "EKGYO": ["Emlak Konut"], "ENJSA": ["Enerjisa"], "ENKAI": ["Enka İnşaat"],
    "EREGL": ["Erdemir", "Ereğli Demir"], "FROTO": ["Ford Otosan"], "GARAN": ["Garanti BBVA", "Garanti Bankası"],
    "GESAN": ["Girişim Elektrik"], "GLYHO": ["Global Yatırım Holding"], "GOODY": ["Goodyear"],
    "GUBRF": ["Gübretaş", "Gübre Fabrikaları"], "GWIND": ["Galata Wind"], "HALKB": ["Halkbank", "Halk Bankası"],
    "HEKTS": ["Hektaş"], "ISCTR": ["Türkiye İş Bankası", "İş Bankası", "İşbank"],
    "ISDMR": ["İsdemir", "İskenderun Demir"], "ISGYO": ["İş GYO", "İş Gayrimenkul"], "ISMEN": ["İş Yatırım"],
    "JANTS": ["Jantsa"], "KARSN": ["Karsan"], "KATMR": ["Katmerciler"], "KCHOL": ["Koç Holding"],
    "KORDS": ["Kordsa"], "KRDMD": ["Kardemir"], "LOGO": ["Logo Yazılım"], "MAVI": ["Mavi Giyim"],
    "MGROS": ["Migros"], "MIATK": ["Mia Teknoloji"], "MPARK": ["MLP Sağlık", "MLP Care", "Medical Park"],
    "NUHCM": ["Nuh Çimento"], "ODAS": ["Odaş Elektrik", "Odaş Enerji"], "OTKAR": ["Otokar"],
    "OYAKC": ["Oyak Çimento"], "PETKM": ["Petkim"], "PGSUS": ["Pegasus"], "RYSAS": ["Reysaş"],
    "SAHOL": ["Sabancı Holding"], "SASA": ["SASA Polyester"], "SELEC": ["Selçuk Ecza"], "SISE": ["Şişecam"],
    "SNGYO": ["Sinpaş GYO", "Sinpaş Gayrimenkul"], "SOKM": ["Şok Marketler"], "TATGD": ["Tat Gıda"],
    "TAVHL": ["TAV Havalimanları"], "TCELL": ["Turkcell"], "THYAO": ["Türk Hava Yolları", "Turkish Airlines"],
    "TKFEN": ["Tekfen"], "TOASO": ["Tofaş"], "TRGYO": ["Torunlar GYO", "Torunlar Gayrimenkul"],
    "TSKB": ["Türkiye Sınai Kalkınma Bankası", "Sınai Kalkınma Bankası"], "TTKOM": ["Türk Telekom"],
    "TTRAK": ["Türk Traktör"], "TUKAS": ["Tukaş"], "TUPRS": ["Tüpraş"], "TURSG": ["Türkiye Sigorta"],
    "ULKER": ["Ülker"], "VAKBN": ["VakıfBank", "Vakıf Bank", "Vakıflar Bankası"],
    "VESBE": ["Vestel Beyaz Eşya"], "VESTL": ["Vestel"], "YKBNK": ["Yapı Kredi"], "ZOREN": ["Zorlu Enerji"],
}
assert set(ALIASES) == set(STOCKS)
# Case-sensitive acronyms (only in capitals they mean the company)
ACRONYMS = {"BİM": "BIMAS", "THY": "THYAO", "TAV": "TAVHL", "ENKA": "ENKAI", "SASA": "SASA", "TSKB": "TSKB"}
# Ticker codes that are ordinary words or names in Turkish capitals: not matched as codes
AMBIGUOUS_CODES = {"DEVA", "LOGO", "MAVI", "BERA", "AYEN"}


def tr_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def build_matchers():
    names = sorted(((tr_lower(a), code) for code, al in ALIASES.items() for a in al), key=lambda x: -len(x[0]))
    name_re = re.compile(r"(?<!\w)(" + "|".join(re.escape(a) for a, _ in names) + r")(?!\w)")
    name_code = dict(names)
    cs = {**ACRONYMS, **{c: c for c in STOCKS if c not in AMBIGUOUS_CODES}}
    cs_re = re.compile(r"(?<![\w#])#?(" + "|".join(re.escape(k) for k in sorted(cs, key=len, reverse=True)) + r")(?![\w])")
    return name_re, name_code, cs_re, cs


def match_companies(text, matchers):
    name_re, name_code, cs_re, cs = matchers
    found = Counter()
    for m in name_re.finditer(tr_lower(text)):   # alternation is longest-first, so spans are not double counted
        found[name_code[m.group(1)]] += 1
    for m in cs_re.finditer(text):
        found[cs[m.group(1)]] += 1
    return found


MD_RE = re.compile(r"(\*\*|__|^#{1,6}\s*)", re.M)


def clean(s):
    s = MD_RE.sub("", s or "")
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def records(raw_dir):
    """Yield (family, source, record) for every message in every archive."""
    for path in sorted(Path(raw_dir).glob("news-*.tar.zst")):
        family = path.name.split("-")[1].split(".")[0]          # gecmis / telegram / rss
        family = {"gecmis": "site"}.get(family, family)
        with tarfile.open(path, "r:zst") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                data = json.load(tar.extractfile(member))
                for r in data.get("messages", []):
                    yield family, path.name, r
        print(f"  read {path.name}", flush=True)


def item_from(family, r):
    articles = [a for a in (r.get("articles") or {}).values() if not a.get("not_article") and a.get("text")]
    msg = clean((r.get("message_versions") or [{}])[-1].get("text") or "")
    if articles:
        a = articles[0]
        title = clean(a.get("title") or "")
        body = clean(a["text"])
        text = (title + "\n\n" + body).strip() if title and not body.startswith(title) else body
        published = a.get("page_published_at") or r.get("published_at")
        url = next(iter(r["articles"]))
    else:
        title, text, published = "", msg, r.get("published_at")
        url = ((r.get("message_versions") or [{}])[-1].get("urls") or [None])[0]
    return {"record_id": f"{family}:{r['record_id']}", "family": family,
            "source": (r.get("source") or {}).get("channel_title"), "published_at": published, "url": url,
            "title": title, "text": text}


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", tr_lower(s))).strip()


def shingles(s, k=3, limit=600):
    w = norm(s[:limit]).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with the news-*.tar.zst archives")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2023-01-01", help="inclusive")
    ap.add_argument("--end", default="2026-07-01", help="exclusive")
    ap.add_argument("--min-chars", type=int, default=80)
    ap.add_argument("--max-chars", type=int, default=6000, help="text given to the labeler is cut here")
    ap.add_argument("--window-hours", type=int, default=72)
    ap.add_argument("--jaccard", type=float, default=0.7)
    args = ap.parse_args()

    matchers = build_matchers()
    funnel = Counter()
    rows = []
    print("step 1-2: read, clean, match companies", flush=True)
    for family, archive, r in records(args.raw):
        funnel["raw"] += 1
        it = item_from(family, r)
        if not it["published_at"] or not args.start <= it["published_at"][:10] < args.end:
            continue
        funnel["in_period"] += 1
        if len(it["text"]) < args.min_chars:
            continue
        funnel["long_enough"] += 1
        found = match_companies(it["text"], matchers)
        if not found:
            continue
        funnel["with_company"] += 1
        it["text"] = it["text"][:args.max_chars]
        it["companies"] = sorted(found)
        it["mentions"] = json.dumps(dict(found))
        rows.append(it)
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, format="ISO8601")
    df = df.sort_values(["published_at", "record_id"]).reset_index(drop=True)

    print("step 3: deduplicate", flush=True)
    df["text_hash"] = df["text"].map(lambda t: hashlib.sha1(norm(t).encode("utf-8")).hexdigest())
    df["dup_of"] = None
    first = {}
    for i, h in zip(df.index, df["text_hash"]):
        if h in first:
            df.at[i, "dup_of"] = df.at[first[h], "record_id"]
        else:
            first[h] = i
    funnel["exact_duplicates"] = int(df["dup_of"].notna().sum())

    window = timedelta(hours=args.window_hours)
    groups = defaultdict(list)            # company -> [(group start time, shingles, record_id)]
    sh = {}
    for i in df.index[df["dup_of"].isna()]:
        t, rid = df.at[i, "published_at"], df.at[i, "record_id"]
        s = sh.setdefault(i, shingles(df.at[i, "text"]))
        dup = None
        for code in df.at[i, "companies"]:
            g = groups[code]
            while g and t - g[0][0] > window:
                g.pop(0)
            for start, s2, rid2 in g:
                if len(s & s2) / max(1, len(s | s2)) >= args.jaccard:
                    dup = rid2
                    break
            if dup:
                break
        if dup:
            df.at[i, "dup_of"] = dup
        else:
            for code in df.at[i, "companies"]:
                groups[code].append((t, s, rid))
    funnel["near_duplicates"] = int(df["dup_of"].notna().sum()) - funnel["exact_duplicates"]
    kept = df[df["dup_of"].isna()].drop(columns=["dup_of", "text_hash"])
    funnel["kept_items"] = len(kept)
    funnel["kept_item_company_pairs"] = int(kept["companies"].map(len).sum())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(out / "news_items.parquet", index=False)
    df[["record_id", "dup_of"]].dropna().to_parquet(out / "news_duplicates.parquet", index=False)
    by = {"by_family": kept["family"].value_counts().to_dict(),
          "by_year": kept["published_at"].dt.year.value_counts().sort_index().astype(int).to_dict(),
          "companies_per_item": kept["companies"].map(len).value_counts().sort_index().astype(int).to_dict(),
          "top_companies": Counter(c for cs in kept["companies"] for c in cs).most_common(15)}
    report = {"funnel": dict(funnel), **{k: {str(a): b for a, b in v.items()} if isinstance(v, dict) else v
                                          for k, v in by.items()}}
    (out / "funnel.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
