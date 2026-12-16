"""Shared pieces: the 95 tracked stocks, paths and the output validator.

Port of FinTreX llm-etiket araclar/ortak.py with English identifiers. Everything the model sees is kept
identical to FinTreX so KAP and news labels come from the same prompt: the rules file (KURALLAR.md,
unchanged), the Turkish label schema (kapsam / yon / guven / not) and the Turkish validation messages
(they are sent back to the model when an answer is rejected).
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
OUTPUT = ROOT / "output"
RULES = ROOT / "KURALLAR.md"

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

# Label schema, identical to FinTreX (kapsam = scope, yon = direction, guven = confidence, not = note)
SCOPES = {"hisse", "sektor", "makro", "yok"}
CONFIDENCES = {"yuksek", "orta", "dusuk"}
FIELDS = {"n", "kapsam", "yon", "guven", "not"}
ALL = "TUMU"


def rules_version():
    return hashlib.md5(RULES.read_bytes()).hexdigest()[:8]


def answer_lines(text):
    """JSON lines out of the model's answer: tolerate code fences and blank lines."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        out.append(line)
    return out


def validate(text, expected):
    """Parse and check the answer against the batch's item ids. Returns (records, errors).

    Error messages are Turkish on purpose: they are shown to the model on retry, as in FinTreX.
    """
    records, errors, seen = [], [], set()
    for i, line in enumerate(answer_lines(text), 1):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"satır {i}: geçerli JSON değil: {line[:80]}")
            continue
        if not isinstance(r, dict):
            errors.append(f"satır {i}: nesne değil")
            continue
        n = r.get("n")
        extra = set(r) - FIELDS
        if extra:
            errors.append(f"{n}: bilinmeyen alan {sorted(extra)}")
        if n not in expected:
            errors.append(f"satır {i}: bilinmeyen n={n!r}")
            continue
        if n in seen:
            errors.append(f"{n}: iki kez yazılmış")
            continue
        seen.add(n)
        scope, direction, confidence = r.get("kapsam"), r.get("yon"), r.get("guven")
        if scope not in SCOPES:
            errors.append(f"{n}: kapsam geçersiz {scope!r}")
        if confidence not in CONFIDENCES:
            errors.append(f"{n}: guven geçersiz {confidence!r}")
        if not isinstance(r.get("not", ""), str):
            errors.append(f"{n}: not metin değil")
        if not isinstance(direction, dict):
            errors.append(f"{n}: yon nesne değil")
            continue
        for k, v in direction.items():
            if k != ALL and k not in STOCKS:
                errors.append(f"{n}: {k} izlenen 95 hisseden biri değil")
            if not isinstance(v, int) or isinstance(v, bool) or not -2 <= v <= 2:
                errors.append(f"{n}: {k} yönü -2..2 tam sayı olmalı, {v!r} yazılmış")
        if scope == "yok" and direction:
            errors.append(f"{n}: kapsam yok ise yon boş olmalı")
        if scope == "makro" and set(direction) != {ALL}:
            errors.append(f"{n}: makro için yon yalnız TUMU içermeli")
        if scope in ("hisse", "sektor") and (not direction or ALL in direction):
            errors.append(f"{n}: {scope} için en az bir hisse kodu gerekli, TUMU olmamalı")
        records.append(r)
    missing = [n for n in expected if n not in seen]
    if missing:
        errors.append(f"eksik haberler: {', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}")
    return records, errors
