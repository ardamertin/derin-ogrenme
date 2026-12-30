# Ödev 1: Ağ Ayarlarının Regresyona Etkisi

## 30 saniyede anlat
Ağa `y = 1 + sin(π·p/4)` eğrisini (p: -2 ile 2 arası, 81 nokta) taklit etmeyi öğrettim. Altı ayarı sırayla değiştirdim ve her adımda en iyisini sabitleyip sonrakine geçtim. En iyi sonucu küçük bir ağ verdi.

## Kodda nerede (`Backprop_odev1_ogrenci.py`)
| Kısım | Ne yapıyor |
|---|---|
| `p`, `t` (üstte) | Veri ve hedef eğri |
| `calistir()` | Ağı kurar ve 300 epoch eğitir. İleri geçiş ve geri yayılım `m.fit` içinde Keras tarafından yapılır |
| `Kayit` | Her epoch'ta hatayı ve R²'yi saklar |
| `deneyler` listesi | 6 deney |
| `en_iyi()` ve alttaki `for` | En düşük RMSE'yi seçip sonraki deneye taşır, grafik çizer |

`ek_kontrol.py`, geride kalan üç ayarı (RMSProp, 10 katman, 50 nöron) yeniden inceler.

## Sonuçlar
| Deney | En iyi | Not |
|---|---|---|
| Aktivasyon | tanh (RMSE 0.0147) | Lineer en kötü (0.088) |
| Öğrenme hızı | 0.1 | 0.001 yetişemedi (0.455) |
| Optimizer | ADAM (0.0106) | RMSProp 0.110 |
| Başlangıç dağılımı | uniform (0.0101) | normal'den farkı çok küçük |
| Gizli katman | 1 | 10 ve 20 katman öğrenemedi (R² ≈ 0) |
| Nöron | 2 | 50 nöron daha kötü (0.075) |

![En iyi nöron sayısı](grafikler/Tablo6_noron_en_iyi.png)

## Hoca sorabilir
- **RMSE ve R² ne?** RMSE ortalama hata büyüklüğü (küçük iyi), R² eğrinin ne kadar açıklandığı (1 kusursuz).
- **Geri yayılım ne?** Çıkıştaki hatanın her ağırlığa düşen payını geriye doğru hesaplamak.
- **Neden tanh iyi?** Muhtemelen hedef eğri de tanh gibi yumuşak ve sınırlı olduğu için.
- **Derin ağ neden bozuldu?** Muhtemelen doyma ve sönen gradyan; ağ sabit bir değere takıldı.
- **Sınırın ne?** Tek tohum (12); küçük farklar kesin değil.
