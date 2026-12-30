# AND Kapısı: Tek Nöron (Perceptron)

## 30 saniyede anlat
Tek bir nörona AND kapısını öğrettim: iki giriş de 1 ise çıkış 1, diğer durumlarda 0. Nöron tahmin yapıyor, yanlışsa ağırlıklarını düzeltiyor, hata sıfır olunca duruyor. Kütüphane kullanmadım.

## Kodda nerede (`main.py`)
| Kısım | Ne yapıyor |
|---|---|
| `x`, `y` | 4 giriş ve doğru cevaplar |
| `w1, w2, b`, `lr = 0.1` | Başlangıç ağırlıkları, eşik kaydırma (bias), öğrenme hızı |
| `z = w1*x1 + w2*x2 + b` | Girişlerin ağırlıklı toplamı |
| `out = 1 if z >= 0 else 0` | Basamak aktivasyonu |
| `w1 += lr * error * x1` | Öğrenme kuralı |
| `while loss != 0` | Hata bitene kadar tekrar |

## Sonuç
3. epoch'ta hata 0 oldu. Ağırlıklar yaklaşık w1 = 0.2, w2 = 0.1, bias = -0.2.

## Hoca sorabilir
- **Epoch ne?** 4 örneğin hepsinin bir kez görülmesi.
- **Bias ne işe yarar?** Karar sınırını kaydırır.
- **XOR da öğrenir miydi?** Hayır. XOR tek bir doğruyla ayrılamaz, gizli katman gerekir.
- **Geri yayılım var mı?** Hayır, tek nöron için perceptron öğrenme kuralı yeterli.
