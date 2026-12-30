# IMDb Film Yorumlarında Duygu Analizi

## 30 saniyede anlat
Film yorumunun olumlu mu olumsuz mu olduğunu tahmin eden bir ağ kurdum (50.000 yorum). Sonra iki şeyi ayrı ayrı değiştirdim: hata ölçüsünü (BCE yerine MSE) ve test yöntemini (tek bölme yerine 5-Fold). Sonuçlar birbirine çok yakın çıktı.

## Model
En sık kelimeler sayıya çevrilir (sözlük 10.000, her yorumdan 200 kelime) → Embedding 32 (kelimeyi vektöre çevirir) → ortalama → Dense 64 → Dropout 0.3 → Dense 32 → sigmoid. Adam, 8 epoch, batch 128, seed 25.

## Kodda nerede (`imdb_odev.ipynb`)
| Bölüm | Ne yapıyor |
|---|---|
| 2. Veri yükleme | `csv_to_sequences()`: yazıyı sayı dizisine çevirir |
| 3. Model | `build_model()`, `metrics_from()`, `run_holdout()`, `run_kfold()` |
| 4. ve 9. Grafikler | Kayıp eğrileri ve karmaşıklık matrisleri |
| 7. Deneyler | Üç deneyin çalıştığı hücre |

## Sonuçlar
| Deney | Doğruluk | F1 | ROC-AUC |
|---|---|---|---|
| Orijinal (BCE, %80/%20) | 0.8734 | 0.8728 | 0.9421 |
| MSE | 0.8795 | 0.8805 | 0.9416 |
| 5-Fold | 0.8701 | 0.8691 | 0.9407 |

![Metrik karşılaştırması](cikti/grafikler/genel_metrik_karsilastirma.png)

## Hoca sorabilir
- **MSE daha mı iyi?** Fark küçük ve tek tohumla ölçüldü; kesin söylenemez. Sınıflandırmada BCE daha uygun.
- **5-Fold ne?** Veri 5 parçaya bölünür, her parça bir kez test olur.
- **Sınırın ne?** Kelime sırası kayboluyor (ortalama alınıyor). Sözlük tüm veriden kuruldu ve tekrar eden yorumlar silinmedi; `imdb-dropout` ödevinde ikisi de düzeltildi.
