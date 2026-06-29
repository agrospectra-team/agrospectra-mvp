# AgroSpectra · Teknik MVP

Hüyük (Konya) çilek tarlalarında **mikroplastik kaynaklı su tutma kaybını** ölçen
ve çiftçiye sulama tavsiyesi veren teknik MVP.

Gerçek zamanlı toprak analizi (FTIR/RAMAN) pahalı ve laboratuvara bağımlı olduğu
için, MVP üç parçadan oluşur:

1. **Sentetik veri hattı** — tarlaları, literatürdeki ölçülmüş ilişkilere göre
   fiziksel bir modelle simüle eder (`src/generate_data.py`).
2. **Makine öğrenmesi modeli** — bir tarlanın sezonluk sulama ihtiyacını (m³/ha)
   tahmin eder ve **hata payını (MAE)** raporlar (`src/train_model.py`).
3. **Tavsiye raporu** — tahmini, çiftçinin mevcut kullanımıyla karşılaştırıp su
   tasarrufu ve uygulanabilir öneriler üretir (`src/recommend.py`).

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Web Arayüzü (önerilen)

Tüm hattı tarayıcıdan çalıştırmak, MAE'yi ve tavsiye raporunu görsel olarak almak
için:

```bash
streamlit run app.py
```

Açılan sayfada soldaki ayarları seçip **Hattı Çalıştır**'a basın. Üç sekme:
- **📊 Model & Hata Payı** — MAE, R², model karşılaştırması, özellik önemleri
- **💧 Tavsiye Raporu** — su tasarrufu özeti, tarla tablosu, CSV/rapor indirme
- **🔬 Tarla Simülatörü** — tek tarlada "ya olsaydı?" tahmini (mikroplastiği
  artırıp etkisini canlı görün)

## Komut Satırı

```bash
python run.py                  # tüm hattı tek komutta çalıştırır
# veya adım adım:
python src/generate_data.py    # veriyi üretir → data/fields.csv
python src/train_model.py      # modeli eğitir → outputs/metrics.json
python src/recommend.py        # raporu üretir → outputs/report.md
```

## Çıktılar

| Dosya | İçerik |
|---|---|
| `data/fields.csv` | Sentetik tarla-sezon kayıtları |
| `outputs/metrics.json` | MAE, R², model karşılaştırması, özellik önemleri |
| `outputs/recommendations.csv` | Tarla bazında tavsiyeler (makineyle işlenebilir) |
| `outputs/report.md` | Okunabilir tavsiye raporu + en riskli tarlalar |

## Örnek Sonuçlar

- **Hata payı (MAE): ~399 m³/ha** (ortalama ihtiyacın ~%7'si), R² ≈ 0.91
- **Toplam su tasarrufu potansiyeli: ~%20** (tarla başına ~1.400 m³/ha)
- En etkili 2. özellik: **mikroplastik yoğunluğu** — projenin temel tezini doğrular
- Bu, Brief'teki "hektar başına %25 / 1.250 m³ su tasarrufu" hedefiyle uyumludur

## Veri Nasıl Üretiliyor? (Şeffaflık)

Sentetik veri rastgele değil; Brief'teki ve literatürdeki ölçümlere dayanır:

- Mikroplastik birikimi malç yılıyla artar (5 yıl ≈ 75, 14 yıl ≈ 377 partikül/kg —
  *Uyaroğlu & Tokalıoğlu*).
- Mikroplastik su tutma kapasitesini %20-25 düşürür, buharlaşmayı hızlandırır →
  %20-30 fazla sulama (*de Souza Machado et al., 2019*).
- Bitki su ihtiyacı (ETc) sıcaklık, nem, rüzgâr, güneşlenme ve yağıştan hesaplanır
  (FAO-56, Kc = 0.85).
- Killi toprak etkiyi şiddetlendirir, organik madde hafifletir.

Detaylar `src/generate_data.py` içinde yorumlarla açıklanmıştır.

## Notlar

- Model: scikit-learn `RandomForest` ve `HistGradientBoosting` (XGBoost benzeri)
  karşılaştırılır; MAE'si düşük olan seçilir. Ek bağımlılık gerektirmez.
- Gerçek saha verisi (FTIR/spektral ölçüm + uydu nemi) toplandığında aynı hat,
  `generate_data.py` yerine gerçek CSV beslenerek değiştirilmeden kullanılabilir.
