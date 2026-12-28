# Devir Notu: IMDB Dropout

**Durum:** Notebook baştan sona iki kez hatasız çalıştı. En iyi epoch sonuçları ve dropout'lu modelin test sonuçları iki koşuda aynı çıktı. Dropout'suz modelin 12. epoch sonucu çok az oynadı (doğruluk 0.8622 ve 0.8623, kayıp 0.4312 ve 0.4364); belgelerdeki sayılar son koşudan.
**Dal:** `imdb-dropout`. `main`'e birleştirildi ([PR 3](https://github.com/ardamertin/derin-ogrenme/pull/3)).

## Bilinmesi gerekenler

- Ortam: Windows 11, yalnızca işlemci (GPU yok), Python 3.12.10, TensorFlow 2.21.0, Keras 3.15.1. Jetson'da çalıştırılmadı.
- Veri kopyalanmadı, `../deep-learning-imdb/IMDB Dataset.csv` yolundan okunuyor. O dosya taşınırsa yol güncellenmeli.
- Sonuç beklenenin tersi: dropout test doğruluğunu artırmadı. Sonucu değiştirmek için ayar yapılmadı.

## İstenirse yapılabilecekler

- Birkaç farklı tohumla tekrar
- Daha düşük dropout oranları (0.2, 0.3)
- Embedding katmanına da dropout eklemek
