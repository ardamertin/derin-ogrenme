# Ödev 2: Diyabet Tahmini

## 30 saniyede anlat
Kişi bilgilerinden "diyabet var / yok" tahmini yapan bir sinir ağı kurdum. Hocanın örnek kodunu temel aldım, her denemede tek bir şeyi değiştirip etkisine baktım. En büyük etkiyi ölçeklemeyi kaldırmak ve çıkışa tek nöronlu softmax koymak yaptı.

## Model
128 → 64 → 32 nöron (ReLU), arada Dropout 0.2, sigmoid çıkış. Adam, 10 epoch, batch 64, eşik 0.5, seed 42. %80 eğitim, %20 test (20.000 kişi, 1.700'ü diyabetli).

## Kodda nerede (`Diyabet_odev2_ogrenci.py`)
| Kısım | Ne yapıyor |
|---|---|
| `veri()` | Yazı sütunlarını 0/1 sütunlara çevirir (`get_dummies`) |
| `model_kur()` | Ağ |
| `olcutler()` | Doğruluk, F1, AUC, karmaşıklık matrisi |
| `tek_deneme()` | Bölme, ölçekleme, eğitim |
| `kfold_deneme()` | 5 parçalı çapraz doğrulama |
| `DENEMELER` | Denemelerin listesi |

Veri dosyası (CSV) repoda yok; kod onu dışarıdan alır: `python Diyabet_odev2_ogrenci.py <csv> <cikti_klasoru>`

## Sonuçlar
| Deneme | F1 | Kaçırılan hasta |
|---|---|---|
| Orijinal | 0.795 | 569 |
| drop_first=False | 0.790 | 585 |
| 5-Fold | 0.795 | 2785 (100.000 kişide) |
| Ölçekleme yok | 0.549 | 1056 |
| Softmax, 1 nöron | 0.157 | 0 (herkese "hasta" dedi) |
| MSE kaybı | 0.790 | 582 |
| Ek: softmax, 2 nöron | 0.797 | 565 |

![Ölçekleme yok](grafikler/3_Scaler_Yok.png)

## Hoca sorabilir
- **Neden ölçekledin?** Yaş, şeker gibi sayıların aralıkları çok farklı; büyük olanlar öğrenmeyi bozuyor.
- **Softmax neden çalışmadı?** Softmax çıkışların toplamını 1 yapar; tek çıkış hep 1 olur.
- **Accuracy %97, sorun ne?** Veri dengesiz. Hastaların yaklaşık üçte biri kaçıyor (recall 0.67).
- **5-Fold ne gösterdi?** Sonuç veri bölmesine pek bağlı değil (F1 0.787-0.801).
