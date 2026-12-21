# BERTurk word attributions (Integrated Gradients)

Top words by attribution towards positive (+) and negative (−); scores in logit units.

| Example | LLM label | p(positive) | top + words | top − words |
|---|---|---|---|---|
| ASELS · Geleceğe Dönük Değerlendirmeler | positive | 0.67 | Aselsan (+0.56), ASELSAN (+0.08), ASELSAN (+0.07), Milyar (+0.07), FAVÖK (+0.06), SANAYİ (+0.05) | bildirimi (-0.07), Arındırılmış (-0.07), : (-0.07), Değerlendirmeler (-0.06), ın (-0.05), : (-0.05) |
| THYAO · Özel Durum Açıklaması (Genel) | positive | 0.57 | Türk (+0.09), başlatılmasına (+0.08), THYAO (+0.08), Açılışı (+0.07), Yolları (+0.05), başkenti (+0.05) | KAP (-0.05), Hat (-0.05), Hava (-0.05), . (-0.05), ( (-0.05), YOLLARI (-0.04) |
| ANHYT · Finansal Rapor | positive | 0.62 | HAYAT (+0.13), ANADOLU (+0.10), Hayat (+0.06), sonuçlar (+0.05), 2025 (+0.04), kârı (+0.03) | bildirimi (-0.06), Bildirimi (-0.04), : (-0.03), : (-0.02), Rapor (-0.02), Finansal (-0.02) |
| ALBRK · Finansal Rapor | negative | 0.13 | ALBARAKA (+0.04), kârı (+0.02), . (+0.01), sonuçlar (+0.01), ortaklık (+0.01), Finansal (+0.01) | Albaraka (-0.33), % (-0.16), 86 (-0.15), 88 (-0.14), % (-0.13), - (-0.07) |
| PETKM · Kredi Derecelendirmesi | negative | 0.33 | PETROKİMYA (+0.34), PETKM (+0.12), HOLDİNG (+0.08), Derecelendirmesi (+0.06), PETKİM (+0.06), Caa1 (+0.04) | Petkim (-0.53), negatiftir (-0.39), görünümü (-0.07), Şirketimizin (-0.06), Kredi (-0.06), Kredi (-0.05) |
| ODAS · Özel Durum Açıklaması (Genel) | negative | 0.35 | ODAS (+0.12), ODAŞ (+0.08), TİCARET (+0.03), boşalan (+0.03), Merhumeye (+0.02), yapan (+0.02) | Odaş (-0.29), Vefatı (-0.12), Elektrik (-0.10), vefat (-0.08), KAP (-0.05), Bildirimi (-0.05) |
| ECZYT · Finansal Rapor | positive | 0.33 | Yatırım (+0.37), ortaklık (+0.06), Eczacıbaşı (+0.05), + (+0.05), sonuçlar (+0.05), 31 (+0.04) | 31 (-0.20), YATIRIM (-0.20), % (-0.20), . (-0.07), HOLDİNG (-0.06), 2025 (-0.05) |
| KARSN · Finansal Rapor | negative | 0.85 | KARSAN (+0.84), Karsan (+0.50), TİCARET (+0.36), KARSN (+0.24), VE (+0.21), TL (+0.14) | Finansal (-0.45), bildirimi (-0.30), : (-0.19), . (-0.16), . (-0.12), . (-0.11) |
| LOGO · Payların Geri Alınmasına İlişkin Bildirim | negative | 0.41 | Yazılım (+0.16), Logo (+0.08), YAZILIM (+0.05), duyurulan (+0.05), YAZILIM (+0.05), Tutarı (+0.04) | bildirimi (-0.20), Geri (-0.10), Alınmasına (-0.09), YAZILIM (-0.09), Bildirim (-0.08), adet (-0.08) |
