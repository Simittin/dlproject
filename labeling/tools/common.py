"""Shared pieces of the labeler: paths, the tracked companies and the answer validator.

Label schema (proposal, Section III): each (item, company) pair gets
  label      positive | negative | neutral   (neutral pairs are dropped before training)
  confidence high | medium | low             (low-confidence pairs are dropped before training)
  reason     short English justification, for the manual label check
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
OUTPUT = ROOT / "output"
PROMPT = ROOT / "PROMPT.md"

# The 95 Borsa Istanbul companies whose KAP disclosures were collected (kapscrapper companies.txt)
STOCKS = {
    "AEFES": "Anadolu Efes", "AGHOL": "Anadolu Grubu Holding", "AKBNK": "Akbank", "AKCNS": "Akçansa",
    "AKENR": "Akenerji", "AKSA": "Aksa Akrilik", "AKSEN": "Aksa Enerji", "ALARK": "Alarko Holding",
    "ALBRK": "Albaraka Türk", "ALGYO": "Alarko Gayrimenkul", "ANHYT": "Anadolu Hayat Emeklilik",
    "ANSGR": "Anadolu Sigorta", "ARCLK": "Arçelik", "ARDYZ": "ARD Grup Bilişim", "ASELS": "Aselsan",
    "AYEN": "Ayen Enerji", "AYGAZ": "Aygaz", "BERA": "Bera Holding", "BIMAS": "BİM Birleşik Mağazalar",
    "BRISA": "Brisa", "BRSAN": "Borusan Birleşik Boru", "BRYAT": "Borusan Yatırım", "BTCIM": "Batıçim",
    "CANTE": "Çan2 Termik", "CCOLA": "Coca-Cola İçecek", "CEMTS": "Çemtaş", "CIMSA": "Çimsa",
    "CLEBI": "Çelebi Hava Servisi", "DEVA": "Deva Holding", "DOAS": "Doğuş Otomotiv", "DOHOL": "Doğan Holding",
    "ECILC": "Eczacıbaşı İlaç", "ECZYT": "Eczacıbaşı Yatırım", "EGEEN": "Ege Endüstri", "EGGUB": "Ege Gübre",
    "EKGYO": "Emlak Konut GYO", "ENJSA": "Enerjisa", "ENKAI": "Enka İnşaat", "EREGL": "Ereğli Demir Çelik (Erdemir)",
    "FROTO": "Ford Otosan", "GARAN": "Garanti BBVA", "GESAN": "Girişim Elektrik", "GLYHO": "Global Yatırım Holding",
    "GOODY": "Goodyear", "GUBRF": "Gübre Fabrikaları", "GWIND": "Galata Wind", "HALKB": "Halkbank",
    "HEKTS": "Hektaş", "ISCTR": "İş Bankası", "ISDMR": "İskenderun Demir Çelik", "ISGYO": "İş GYO",
    "ISMEN": "İş Yatırım", "JANTS": "Jantsa", "KARSN": "Karsan", "KATMR": "Katmerciler", "KCHOL": "Koç Holding",
    "KORDS": "Kordsa", "KRDMD": "Kardemir", "LOGO": "Logo Yazılım", "MAVI": "Mavi Giyim", "MGROS": "Migros",
    "MIATK": "Mia Teknoloji", "MPARK": "MLP Sağlık (Medical Park)", "NUHCM": "Nuh Çimento", "ODAS": "Odaş Elektrik",
    "OTKAR": "Otokar", "OYAKC": "Oyak Çimento", "PETKM": "Petkim", "PGSUS": "Pegasus", "RYSAS": "Reysaş",
    "SAHOL": "Sabancı Holding", "SASA": "SASA Polyester", "SELEC": "Selçuk Ecza", "SISE": "Şişecam",
    "SNGYO": "Sinpaş GYO", "SOKM": "Şok Marketler", "TATGD": "Tat Gıda", "TAVHL": "TAV Havalimanları",
    "TCELL": "Turkcell", "THYAO": "Türk Hava Yolları", "TKFEN": "Tekfen", "TOASO": "Tofaş", "TRGYO": "Torunlar GYO",
    "TSKB": "Türkiye Sınai Kalkınma Bankası", "TTKOM": "Türk Telekom", "TTRAK": "Türk Traktör", "TUKAS": "Tukaş",
    "TUPRS": "Tüpraş", "TURSG": "Türkiye Sigorta", "ULKER": "Ülker", "VAKBN": "VakıfBank",
    "VESBE": "Vestel Beyaz Eşya", "VESTL": "Vestel Elektronik", "YKBNK": "Yapı Kredi", "ZOREN": "Zorlu Enerji",
}
assert len(STOCKS) == 95

LABELS = {"positive", "negative", "neutral"}
CONFIDENCES = {"high", "medium", "low"}
FIELDS = {"n", "label", "confidence", "reason"}


def prompt_version():
    return hashlib.md5(PROMPT.read_bytes()).hexdigest()[:8]


def validate(text, expected):
    """Parse and check the model's answer against the batch's item ids. Returns (records, errors)."""
    records, errors, seen = [], [], set()
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("```")]
    for i, line in enumerate(lines, 1):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"line {i}: not valid JSON: {line[:80]}")
            continue
        if not isinstance(r, dict):
            errors.append(f"line {i}: not an object")
            continue
        n = r.get("n")
        if set(r) - FIELDS:
            errors.append(f"{n}: unknown fields {sorted(set(r) - FIELDS)}")
        if n not in expected:
            errors.append(f"line {i}: unknown n={n!r}")
            continue
        if n in seen:
            errors.append(f"{n}: written twice")
            continue
        seen.add(n)
        if r.get("label") not in LABELS:
            errors.append(f"{n}: label must be one of {sorted(LABELS)}, got {r.get('label')!r}")
        if r.get("confidence") not in CONFIDENCES:
            errors.append(f"{n}: confidence must be one of {sorted(CONFIDENCES)}, got {r.get('confidence')!r}")
        if not isinstance(r.get("reason", ""), str):
            errors.append(f"{n}: reason must be a string")
        records.append(r)
    missing = [n for n in expected if n not in seen]
    if missing:
        errors.append(f"missing items: {', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}")
    return records, errors
