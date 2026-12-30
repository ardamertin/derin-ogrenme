# Ödev 4: Karaciğer Hastalığı Tahmini

**Ad:** Arda Mert İnce | **No:** 363425012

Indian Liver Patient (ILPD) veri setinde lojistik regresyon, random forest ve küçük bir derin sinir ağını (DNN) karşılaştırdım. `SEED = 12`.

## 30 saniyede anlat
Kan değerlerinden karaciğer hastalığı tahmini için üç modeli karşılaştırdım. Sinir ağının testteki AUC'si en yüksekti ama fark kesin değil; daha basit olan lojistik regresyonu seçtim.

## Kodda nerede (`odev4_karaciger.ipynb`)
1-2. Veri ve temizlik, 3. `on_isleme()`, 4. Modeller (`dnn_kur()`, `tahmin_et()`), 5. Ölçütler, 6. 5-Fold, 7. Test, 8. Grafikler, 9. Etkili özellikler, 10. Sonuç.

## Hoca sorabilir
- **AUC ne?** Hasta ile sağlamı ayırma gücü (0.5 rastgele, 1 kusursuz).
- **Dengeli doğruluk neden?** Verinin yaklaşık %71'i hasta; düz doğruluk yanıltıyor.
- **log1p neden?** Birkaç çok büyük değerin etkisini azaltmak için.
- **Erken durdurma ne?** Doğrulama kaybı 20 epoch düşmezse eğitim durur.

## Yöntem

- 583 satırdan birebir tekrar eden 13 satır silindi, 570 kaldı.
- %80 eğitim, %20 test (114 kişi). Eğitim kısmında ayrıca 5 katlı çapraz doğrulama yapıldı.
- Ön işleme: medyanla doldurma, çarpık sütunlarda `log1p`, StandardScaler. Üç modelde aynı.
- Üç modelde de dengeli sınıf ağırlığı var, karar eşiği 0.5.

## Sonuçlar

| Model | CV ROC-AUC | Test ROC-AUC | Test dengeli doğruluk | Test doğruluk |
|---|---|---|---|---|
| Hep "hasta" diyen | - | 0.500 | 0.500 | 0.711 |
| Lojistik regresyon | 0.734 ± 0.067 | 0.772 | 0.751 | 0.711 |
| Random forest | 0.726 ± 0.065 | 0.750 | 0.673 | 0.702 |
| DNN | 0.736 ± 0.070 | 0.807 | 0.751 | 0.711 |

DNN testte en yüksek AUC'yi aldı ama test seti küçük ve farkların %95 aralıkları sıfırı içeriyor. Yani üç model arasında kesin bir kazanan yok.

## Çalıştırma

```
pip install numpy pandas matplotlib scikit-learn tensorflow notebook
jupyter notebook odev4_karaciger.ipynb
```

Notebook'u bu klasörün içinden açın. Çalışması yaklaşık 1 dakika sürüyor.

## Dosyalar

- `odev4_karaciger.ipynb`: kod, çıktılar ve yorumlar
- `veri/ilpd.csv`: UCI'den indirilen, değiştirilmemiş veri
- `sonuclar/`: sonuç tabloları (CSV)
- `DEVIR.md`: devir notu

**Veri kaynağı:** Ramana, B. ve Venkateswarlu, N. *ILPD (Indian Liver Patient Dataset)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5D02C (CC BY 4.0)
