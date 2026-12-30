# IMDB Yorumlarında Dropout Etkisi

**Ad:** Arda Mert İnce | **No:** 363425012

Dropout, eğitimde bazı nöronları rastgele kapatıp ezberlemeyi azaltmayı amaçlar. Aynı modeli önce dropout'suz, sonra dropout'lu (0.5) eğitip karşılaştırdım. `SEED = 12`.

## 30 saniyede anlat
Aynı yorum sınıflandırma ağını önce dropout'suz, sonra dropout'lu eğittim. Dropout bu deneyde test sonucunu iyileştirmedi; asıl fayda 2. epoch'ta durmaktan geldi.

## Kodda nerede (`imdb_dropout.ipynb`)
1. Veri ve temizlik, 2. Yazıyı sayıya çevirme, 3. `model_kur()` ve `egit()`, 4-5. İki eğitim, 6. Test ve bootstrap, 7. Grafikler, 8. Sonuç.

## Hoca sorabilir
- **Dropout ne?** Eğitimde nöronları rastgele kapatır; tahminde hepsi açıktır.
- **Neden işe yaramadı?** Denemedim, tahminim: parametrelerin çoğu Embedding'de, dropout ise ondan sonra.
- **Bootstrap ne?** Test örneklerini tekrar tekrar rastgele çekip farkın güven aralığına bakmak.

## Yöntem

- Veri: repodaki `deep-learning-imdb/IMDB Dataset.csv`. 50.000 yorumdan tekrar eden 418'i silindi.
- Bölme: %60 eğitim, %20 doğrulama, %20 test (9.917 yorum).
- Model: Embedding (32) → ortalama → Dense 64 → Dense 32 → sigmoid. 12 epoch, Adam, batch 128.
- "En iyi epoch" doğrulama kaybına göre seçildi, test yalnızca sonda kullanıldı.

## Test sonuçları

| Model | Durum | Doğruluk | F1 | ROC-AUC | Kayıp |
|---|---|---|---|---|---|
| Dropout'suz | En iyi epoch (2) | 0.8892 | 0.8908 | 0.9549 | 0.2725 |
| Dropout'lu | En iyi epoch (2) | 0.8839 | 0.8835 | 0.9539 | 0.2792 |
| Dropout'suz | Son epoch (12) | 0.8623 | 0.8599 | 0.9375 | 0.4364 |
| Dropout'lu | Son epoch (12) | 0.8429 | 0.8588 | 0.9424 | 0.5141 |

Dropout ezberlemeyi 3-10. epoch arasında yavaşlattı ama durdurmadı ve test doğruluğunu artırmadı. En çok işe yarayan, 2. epoch'ta durmak oldu. Tek tohum ve tek oran denendiği için bu genel bir kural sayılmaz.

## Çalıştırma

```
pip install numpy pandas matplotlib scikit-learn tensorflow notebook
jupyter notebook imdb_dropout.ipynb
```

Notebook'u bu klasörün içinden açın. Windows 11 bir bilgisayarda, yalnızca işlemciyle (GPU'suz) yaklaşık 2 dakika sürdü.

## Dosyalar

- `imdb_dropout.ipynb`: kod, çıktılar ve yorumlar
- `sonuclar/`: test sonuçları ve epoch geçmişleri (CSV)
- `DEVIR.md`: devir notu
