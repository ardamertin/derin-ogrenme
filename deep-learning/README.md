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

## Satır satır anlatım
- `x`: 4 giriş, `y`: doğru cevaplar `[0,0,0,1]`.
- `w1, w2 = 0.1`: ağırlık, yani her girişin önemi.
- `b = -0.1`: bias, karar sınırını kaydıran sayı.
- `lr = 0.1`: her hatada ne kadar düzelteceği.
- `while loss != 0`: hata bitene kadar tekrarla.
- `for`: 4 örneği tek tek gez.
- `z = w1*x1 + w2*x2 + b`: toplamı hesapla.
- `out = 1 if z >= 0 else 0`: sıfır ve üstüyse 1 de.
- `error = y - out`: 0 ise doğru, 1 veya -1 ise yanlış.
- `loss += abs(error)`: o turdaki yanlış sayısı.
- `w += lr * error * x`, `b += lr * error`: yanlışsa düzelt.

## Tahtada örnek (ilk tur)
- Giriş (0,1): z = 0.1 - 0.1 = 0, nöron 1 dedi, doğrusu 0. `w2` 0'a, `b` -0.2'ye iner.
- Giriş (1,1): z = -0.1, nöron 0 dedi, doğrusu 1. `w1` 0.2, `w2` 0.1, `b` -0.1 olur.

Yanlış sayısı turlarda 2, 3, 0 diye gitti.

## Sonuç
3. epoch'ta hata 0 oldu. Ağırlıklar yaklaşık w1 = 0.2, w2 = 0.1, bias = -0.2.

## Hoca sorabilir
- **Epoch ne?** 4 örneğin hepsinin bir kez görülmesi.
- **Bias ne işe yarar?** Karar sınırını kaydırır.
- **XOR da öğrenir miydi?** Hayır. XOR tek bir doğruyla ayrılamaz, gizli katman gerekir.
- **Geri yayılım var mı?** Hayır, tek nöron için perceptron öğrenme kuralı yeterli.
- **`batch_size` nerede kullanılıyor?** Hiçbir yerde, tanımlı ama boşta. Ağırlıklar her örnekten sonra güncelleniyor.
- **(1,0) için elle hesapta z = 0 çıkıyor, 1 demez mi?** Bilgisayarda `b` = -0.20000000000000004 olduğu için z sıfırın çok az altında kalıyor ve 0 diyor. Bu ondalık yuvarlama sayesinde.
