"""
AgroSpectra · Sentetik Tarla Veri Hattı
========================================

Gerçek zamanlı toprak analizi (FTIR/RAMAN) pahalı ve laboratuvara bağımlı
olduğu için, MVP aşamasında Hüyük'teki çilek tarlalarını SİMÜLE EDEN sentetik
bir veri seti üretiyoruz. Veriler uydurma değil; Proje Brief'indeki ve
literatürdeki ölçülmüş ilişkilere göre fiziksel bir modelle türetiliyor:

  - Mikroplastik birikimi malç kullanım yılıyla artar.
    (Uyaroğlu & Tokalıoğlu: 5 yıl ≈ 75 partikül/kg, 14 yıl ≈ 377 partikül/kg)
  - Mikroplastik, toprağın su tutma kapasitesini %20-25 azaltır ve dikey
    mikro-kanallarla buharlaşmayı hızlandırır → çiftçi %20-30 fazla sular.
    (de Souza Machado et al., 2019)
  - Killi toprakta (Hüyük) etki daha şiddetli; organik madde etkiyi hafifletir.
  - Bitki su ihtiyacı (ETc) sıcaklık, nem, rüzgâr, güneşlenme ve yağışa bağlıdır.

Hedef değişken (model bunu tahmin edecek):
    irrigation_need_m3_ha  →  bir sezonda gerçekten gereken sulama suyu (m³/ha)

Ayrıca her tarla için, çiftçinin BUGÜN uyguladığı (genelde fazla) sulama miktarı
'current_use_m3_ha' olarak üretilir; tavsiye raporu tasarrufu buradan hesaplar.
"""

import numpy as np
import pandas as pd

# Çilek için bitki katsayısı (FAO-56). Sezon boyu ortalama.
KC_STRAWBERRY = 0.85


def _microplastic_from_mulch(mulch_years, rng):
    """Malç kullanım yılından mikroplastik yoğunluğu (partikül/kg).

    Brief'teki iki ölçüm noktasından (5 yıl → 75.5, 14 yıl → 377.3) doğrusal
    eğim çıkarılır: ~33.5 partikül/kg/yıl. Üstüne saha değişkenliği eklenir.
    """
    base = 33.5 * mulch_years - 92.0
    noise = rng.normal(0, 20, size=len(mulch_years))
    return np.clip(base + noise, 5, None)


def _reference_et(temp_c, humidity_pct, wind_ms, solar_mj):
    """Basitleştirilmiş referans evapotranspirasyon, ET0 (mm/gün).

    Penman-Monteith'in MVP için sadeleştirilmiş, şeffaf bir yaklaşımı:
    sıcaklık ve güneşlenme artırır, nem azaltır, rüzgâr artırır.
    """
    return 1.2 + 0.14 * temp_c - 0.02 * humidity_pct + 0.25 * wind_ms + 0.05 * solar_mj


def generate(n_fields=120, seasons=3, seed=42):
    """Sentetik tarla-sezon kayıtları üretir ve DataFrame döndürür.

    n_fields tarla × seasons sezon = toplam gözlem. Her tarlanın kil oranı,
    organik maddesi ve malç geçmişi sabit kalır; hava ve uydu nem verisi
    sezondan sezona değişir.
    """
    rng = np.random.default_rng(seed)

    # --- Tarla bazlı (zamanla sabit) özellikler ---
    field_ids = np.arange(1, n_fields + 1)
    clay = rng.uniform(28, 55, n_fields)            # Hüyük killi toprak (%)
    organic = rng.uniform(0.6, 3.5, n_fields)       # organik madde (%)
    mulch_base = rng.integers(0, 16, n_fields)      # malç kullanım yılı

    rows = []
    for s in range(seasons):
        # Malç her sezon bir yıl daha eskir
        mulch_years = mulch_base + s
        microplastic = _microplastic_from_mulch(mulch_years, rng)

        # --- Sezonluk hava / uydu verisi ---
        season_days = rng.integers(120, 181, n_fields)         # çilek sezonu
        temp_c = rng.uniform(18, 32, n_fields)                 # ort. sıcaklık
        humidity = rng.uniform(30, 75, n_fields)               # bağıl nem (%)
        wind = rng.uniform(0.5, 5.0, n_fields)                 # rüzgâr (m/s)
        solar = rng.uniform(12, 28, n_fields)                  # güneşlenme (MJ/m²)
        rain = rng.uniform(50, 300, n_fields)                  # sezon yağışı (mm)
        soil_moisture = rng.uniform(8, 35, n_fields)           # uydu nemi SMAP (%)

        # --- Fiziksel hedef modeli ---
        et0 = _reference_et(temp_c, humidity, wind, solar)     # mm/gün
        etc_mm = et0 * KC_STRAWBERRY * season_days             # bitki su ihtiyacı
        gross_mm = np.maximum(0, etc_mm - 0.75 * rain)         # etkili yağış düşülür

        # Mikroplastik kaynaklı ek su ihtiyacı (su tutma kaybı + hızlı buharlaşma)
        mp_penalty = np.clip(0.25 * (microplastic / 377.0), 0, 0.30)
        # Kil × mikroplastik: killi toprakta gözenek bozulması daha şiddetli
        clay_mp = 0.10 * (clay / 55.0) * (microplastic / 377.0)
        # Organik madde su tutmayı iyileştirir (ihtiyacı azaltır)
        om_relief = np.clip(0.04 * organic, 0, 0.15)
        # Mevcut toprak nemi ne kadar yüksekse o kadar az sulama gerekir
        sm_relief = 0.4 * (soil_moisture / 100.0)

        adj = 1 + mp_penalty + clay_mp - om_relief
        need_mm = gross_mm * adj * (1 - sm_relief)
        need_m3_ha = need_mm * 10.0                            # 1 mm = 10 m³/ha
        need_m3_ha = np.maximum(500, need_m3_ha + rng.normal(0, 200, n_fields))

        # Çiftçinin bugünkü uygulaması: ihtiyacın %15-35 fazlası (tampon + ALS alışkanlığı)
        over_factor = rng.uniform(1.15, 1.35, n_fields)
        current_use = need_m3_ha * over_factor

        for i in range(n_fields):
            rows.append({
                "field_id": int(field_ids[i]),
                "season": s + 1,
                "mulch_years": int(mulch_years[i]),
                "microplastic_pe_kg": round(float(microplastic[i]), 1),
                "clay_pct": round(float(clay[i]), 1),
                "organic_matter_pct": round(float(organic[i]), 2),
                "soil_moisture_pct": round(float(soil_moisture[i]), 1),
                "temp_c": round(float(temp_c[i]), 1),
                "humidity_pct": round(float(humidity[i]), 1),
                "wind_ms": round(float(wind[i]), 1),
                "solar_mj": round(float(solar[i]), 1),
                "rain_mm": round(float(rain[i]), 1),
                "season_days": int(season_days[i]),
                "current_use_m3_ha": round(float(current_use[i]), 1),
                "irrigation_need_m3_ha": round(float(need_m3_ha[i]), 1),
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate()
    out = "data/fields.csv"
    df.to_csv(out, index=False)
    print(f"[veri] {len(df)} tarla-sezon kaydı üretildi → {out}")
    print(df.head().to_string(index=False))
    print("\nÖzet istatistikler (hedef değişken, m³/ha):")
    print(df["irrigation_need_m3_ha"].describe().round(1).to_string())
