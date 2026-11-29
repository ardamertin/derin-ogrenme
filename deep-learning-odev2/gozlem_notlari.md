# Ödev 2 – Gözlem notları (yorumları kendi cümlelerinle yazmak için ham veri)
Test seti 20.000 örnek (18.300 sağlıklı / 1.700 diyabetli), seed 42.
- Orijinal: Acc 0.9708, Precision 0.9869, Recall 0.6653, Spec 0.9992, F1 0.7948, AUC 0.9772. Zayıf nokta Recall: 1.700 hastanın 569'u kaçırıldı.
- drop_first=False: F1 0.7902, AUC 0.9766 (orijinalden hafif düşük), FP 15→7, FN 569→585. Fark çok küçük; ek sütun yeni bilgi taşımıyor (dummy variable trap), sinir ağı bundan etkilenmiyor. Başka seed'le yön tersine dönebilir.
- 5-Fold: birleşik 100.000 tahmin; F1 0.7948, AUC 0.9761, Acc 0.9705. Fold bazında F1 0.787–0.801, AUC 0.975–0.978 → sonuç bölmeye çok duyarlı değil, tek bölmeli sonuç güvenilir. Daha güvenilir ama 5 kat uzun sürer.
- Scaler yok: F1 0.5486, Recall 0.3788 (FN 1.056), AUC 0.9613 — en büyük kötüleşme. Öznitelikler farklı ölçeklerde (yaş, HbA1c ~5–9, glukoz ~80–300, BMI) → büyük ölçekli girişler gradyanı domine ediyor, 10 epoch'ta yeterince öğrenemiyor. Specificity/Precision yüksek kalıyor çünkü model neredeyse hep "sağlıklı" diyor. (Accuracy 0.947'ye rağmen dengesiz veride yanıltıcı.)
- Softmax (1 nöron): softmax tek elemanlı vektörde daima 1.0 üretir → tüm örnekler "hasta" tahmini: TN=0, FP=18.300, FN=0, TP=1.700, Recall 1.0, Spec 0.0, Acc 0.085 (= hasta oranı), AUC 0.5 (rastgele). Model hiç öğrenemez. İkili sınıflandırmada tek çıkışta sigmoid gerekir; softmax için 2 nöron + categorical kayıp gerekir.
- Ek deney (softmax 2 nöron + sparse CE): F1 0.7973, AUC 0.9767 — sigmoid ile pratikte eşdeğer (iki sınıfta softmax ≈ sigmoid).
- MSE kaybı: F1 0.7898, AUC 0.9749, Recall 0.6576 — BCE'den biraz kötü. MSE sınıflandırmada yanlış sınıflara olasılık cezası olarak zayıf gradyan verir (özellikle sigmoid doygunluğunda).
- Genel: Scaler yokluğu ve tek nöronlu softmax büyük etki yaptı; drop_first, K-fold ve MSE farkları küçük (rastgelelik düzeyine yakın). Tek seed kullanıldı.
