# Devir Notu: Ödev 4

**Durum:** Notebook baştan sona hatasız çalıştı, iki koşuda aynı sonuçları verdi.
**Dal:** `odev4-karaciger`. `main`'e birleştirildi ([PR 1](https://github.com/ardamertin/derin-ogrenme/pull/1)).

## Bilinmesi gerekenler

- Ortam: Windows 11, Python 3.12.10, TensorFlow 2.21.0, Keras 3.15.1, scikit-learn 1.9.1. Başka sürümlerde DNN sayıları biraz değişebilir.
- Etiket: 1 = hasta, 0 = hasta değil (ham dosyada 1 ve 2).
- Model ayarları baştan sabit seçildi, test sonucuna göre ayar yapılmadı.
- Lojistik regresyon ve DNN'in 0.5 eşiğindeki ölçütleri aynı. Hata değil: 114 kişinin 6'sında farklı tahmin yapıyorlar, toplamlar denk geliyor.

## İstenirse yapılabilecekler

- Birden fazla tohumla tekrar (şu an yalnızca 12)
- Karar eşiğini eğitim verisinde ayarlayıp kaçırılan hasta sayısını azaltmak
