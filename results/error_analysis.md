# Error analysis

Main model: `preds_transformer_bert-base-turkish-cased_kap+news_seed42`, test split (n=4428), error rate 7.1 %. `negative %` = share of negative labels in the group.

## By family and error kind

| family | false negative | false positive | ok |
| --- | --- | --- | --- |
| kap | 23 | 26 | 828 |
| news | 114 | 150 | 3287 |

## By LLM label confidence

| family | confidence | n | errors | error % | negative % |
| --- | --- | --- | --- | --- | --- |
| news | medium | 503 | 50 | 9.9 | 79.7 |
| kap | medium | 46 | 4 | 8.7 | 69.6 |
| news | high | 3048 | 214 | 7.0 | 34.3 |
| kap | high | 831 | 45 | 5.4 | 23.5 |

## By text length

| family | length | n | errors | error % | negative % |
| --- | --- | --- | --- | --- | --- |
| kap | >4k | 11 | 2 | 18.2 | 18.2 |
| news | <500 | 280 | 38 | 13.6 | 38.9 |
| news | 2k-4k | 1292 | 113 | 8.7 | 36.7 |
| kap | <500 | 95 | 7 | 7.4 | 14.7 |
| news | 500-1k | 517 | 38 | 7.4 | 58.8 |
| kap | 500-1k | 399 | 22 | 5.5 | 34.1 |
| kap | 1k-2k | 222 | 12 | 5.4 | 23.9 |
| news | 1k-2k | 815 | 42 | 5.2 | 43.8 |
| news | >4k | 647 | 33 | 5.1 | 31.4 |
| kap | 2k-4k | 150 | 6 | 4.0 | 14.7 |

## KAP: by disclosure type (n ≥ 10)

| type | n | errors | error % | negative % |
| --- | --- | --- | --- | --- |
| Finansal Rapor | 224 | 17 | 7.6 | 46.9 |
| Kredi Derecelendirmesi | 55 | 4 | 7.3 | 21.8 |
| Geleceğe Dönük Değerlendirmeler | 15 | 1 | 6.7 | 0.0 |
| Özel Durum Açıklaması (Genel) | 380 | 20 | 5.3 | 16.1 |
| Kar Payı Dağıtım İşlemlerine İlişkin Bildirim | 78 | 1 | 1.3 | 30.8 |
| Finansal Duran Varlık Edinimi | 14 | 0 | 0.0 | 0.0 |
| Pay Alım Satım Bildirimi | 12 | 0 | 0.0 | 100.0 |
| Yeni İş İlişkisi | 45 | 0 | 0.0 | 0.0 |
| İhale Süreci / Sonucu | 19 | 0 | 0.0 | 0.0 |

## News: by source (n ≥ 20)

| source | n | errors | error % | negative % |
| --- | --- | --- | --- | --- |
| Ekonomi • Son Dakika | 46 | 13 | 28.3 | 34.8 |
| BPT Finans | 92 | 15 | 16.3 | 34.8 |
| Para Ajansı | 120 | 16 | 13.3 | 21.7 |
| Sözcü | 496 | 50 | 10.1 | 63.5 |
| Habertürk | 663 | 50 | 7.5 | 33.3 |
| Bloomberg HT | 289 | 19 | 6.6 | 22.1 |
| Takvim | 216 | 14 | 6.5 | 51.4 |
| TGRT HABER | 31 | 2 | 6.5 | 32.3 |
| Cumhuriyet | 454 | 28 | 6.2 | 67.4 |
| Sabah | 1055 | 51 | 4.8 | 29.8 |
| Anadolu Ajansı | 63 | 3 | 4.8 | 20.6 |

## Companies with the highest error rate (n ≥ 20)

| company | n | errors | error % | negative % |
| --- | --- | --- | --- | --- |
| SASA | 48 | 13 | 27.1 | 50.0 |
| TUPRS | 64 | 11 | 17.2 | 53.1 |
| GESAN | 49 | 8 | 16.3 | 32.7 |
| FROTO | 36 | 5 | 13.9 | 25.0 |
| EREGL | 41 | 5 | 12.2 | 75.6 |
| AKSEN | 26 | 3 | 11.5 | 15.4 |
| TAVHL | 37 | 4 | 10.8 | 35.1 |
| TURSG | 108 | 11 | 10.2 | 40.7 |
| MIATK | 30 | 3 | 10.0 | 20.0 |
| AYGAZ | 20 | 2 | 10.0 | 15.0 |

## Calibration: error rate by model confidence

| conf | n | errors | error % | negative % |
| --- | --- | --- | --- | --- |
| <0.5 | 158 | 77 | 48.7 | 49.4 |
| 0.5-0.8 | 208 | 61 | 29.3 | 47.6 |
| 0.8-0.95 | 306 | 72 | 23.5 | 49.7 |
| >0.95 | 3756 | 103 | 2.7 | 35.8 |

## Error overlap with `preds_baseline_kap+news`

| | n |
|---|---|
| both wrong | 193 |
| only main wrong | 120 |
| only other wrong | 329 |
| both right | 3786 |

## Examples: kap, false positive (most confident first)

| company | LLM label | p(positive) | type / source | first line |
|---|---|---|---|---|
| CEMTS | negative (high) | 1.00 | Kar Payı Dağıtım İşlemlerine İlişkin Bildirim | Özet: Olağan Genel Kurul Kar Dağıtım Sonucu |
| AKCNS | negative (medium) | 1.00 | Özel Durum Açıklaması (Genel) | Özet: 31.03.2026 Tarihli Finansal Sonuçlar Bilgilendirme Bülteni |
| KARSN | negative (high) | 1.00 | Finansal Rapor | Özet: 2025 Yılı Konsolide Finansal Rapor |
| PGSUS | negative (high) | 1.00 | Özel Durum Açıklaması (Genel) | Özet: 2026 1.Çeyrek Sunumu ve 31 Mart 2026 Avro UFRS Konsolide Finansal Rapor |
| LOGO | negative (high) | 1.00 | Payların Geri Alınmasına İlişkin Bildirim | Özet: Pay Geri Alım Programı Çerçevesinde Pay Alımı |
| LOGO | negative (high) | 1.00 | Payların Geri Alınmasına İlişkin Bildirim | Özet: Pay Geri Alım Programı Çerçevesinde Pay Alımı |

## Examples: kap, false negative (most confident first)

| company | LLM label | p(positive) | type / source | first line |
|---|---|---|---|---|
| TUKAS | positive (high) | 0.01 | Finansal Tablo ve-veya Dipnot Değişikliği | Özet: 01.01.2025 - 31.12.2025 dönemine ait Finansal Tablolarda yapılan düzeltme |
| EKGYO | positive (high) | 0.01 | Finansal Rapor | Özet: Emlak Konut GYO A.Ş. 2025 4. Çeyrek Bireysel Finansal Raporlar |
| GESAN | positive (high) | 0.01 | Finansal Rapor | Özet: 2026 Yılı 1. Dönem Finansal Raporları |
| KORDS | positive (high) | 0.01 | Özel Durum Açıklaması (Genel) | Özet: PT Indo Kordsa tesisimizde yaşanan sel baskını hakkında güncelleme |
| CIMSA | positive (high) | 0.02 | Finansal Rapor | Özet: 31.12.2025 Finansal Tablo ve Dipnotlar |
| BIMAS | positive (high) | 0.02 | Finansal Rapor | KAP bildirimi: Finansal Rapor |

## Examples: news, false positive (most confident first)

| company | LLM label | p(positive) | type / source | first line |
|---|---|---|---|---|
| ISCTR | negative (medium) | 1.00 | Habertürk | GSO ev sahipliğinde KOBİ-Finansman buluşması düzenlendi - İş-Yaşam Haberleri |
| GOODY | negative (high) | 1.00 | Habertürk | Continental Türkiye'de bayi sayısını ikiye katlayacak |
| ZOREN | negative (high) | 1.00 | Sabah | Rönesans, ‘Gökçedağ RES’i satın aldı |
| BRISA | negative (high) | 1.00 | Habertürk | Continental Türkiye'de bayi sayısını ikiye katlayacak |
| TURSG | negative (medium) | 1.00 | Cumhuriyet | Türkiye Sigorta Birliği, ‘kredi bağımlısı’ yapıyı değiştirmek istiyor: ‘Hayat’ atak peşinde |
| EREGL | negative (medium) | 1.00 | Bloomberg HT | İGA/Bilgen: Jet yakıtları havacılık sektörünü zorluyor |

## Examples: news, false negative (most confident first)

| company | LLM label | p(positive) | type / source | first line |
|---|---|---|---|---|
| TCELL | positive (high) | 0.00 | Sözcü | Anadolu Efes evinde dağıldı |
| HALKB | positive (high) | 0.00 | Takvim | CHP’de ‘sen kovamazsın ben giderim’ istifası / Nimet Özdemir bıraktı |
| EKGYO | positive (high) | 0.00 | Cumhuriyet | Beşiktaş'ın Dikilitaş projesine yönelik tartışmalar sürüyor: Mahallede projeye karşı imza kampanyası başlatıldı |
| TTKOM | positive (high) | 0.00 | Sabah | Beşiktaş GAİN, Türk Telekom’a mağlup! |
| TTKOM | positive (high) | 0.00 | Sabah | Galatasaray, evinde Türk Telekom'a mağlup! |
| ENKAI | positive (high) | 0.00 | Sözcü | BIST 100’de sürpriz kayıp! İşte haftanın kazananları ve kaybedenleri |

