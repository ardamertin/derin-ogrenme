"""
Ödev 2 ek kontrol: tek nöronlu softmax gerçekten öğrenmiyor mu?
Ad: Arda Mert İnce | No: 363425012
Küçük bir yapay veride aynı ağ, bir kez sigmoid bir kez softmax çıkışla eğitilir.
Kayıplar ve ağırlıklar aynı çıkar, ama softmax'ın tahmini hep 1.0 olur.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import keras
from keras import layers

SEED = 42
r = np.random.default_rng(SEED)
X = r.normal(size=(4000, 8)).astype("float32")
y = (X[:, 0] + X[:, 1] * X[:, 2] > 1).astype("float32")

agirliklar = {}
for cikis in ("sigmoid", "softmax"):
    keras.utils.set_random_seed(SEED)
    m = keras.Sequential([layers.Input((8,)), layers.Dense(32, activation="relu"),
                          layers.Dense(1, activation=cikis)])
    m.compile(optimizer="adam", loss="binary_crossentropy")
    h = m.fit(X, y, epochs=4, batch_size=64, verbose=0)
    p = m.predict(X, verbose=0)
    agirliklar[cikis] = m.get_weights()
    print(cikis, "kayıplar:", np.round(h.history["loss"], 4), "| tahmin en az/en çok:", p.min(), p.max())

fark = max(np.abs(a - b).max() for a, b in zip(agirliklar["sigmoid"], agirliklar["softmax"]))
print("Ağırlıklar arasındaki en büyük fark:", fark)
