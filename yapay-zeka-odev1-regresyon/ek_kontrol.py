"""
Ödev 1 ek kontrol: RMSProp, 10 katman ve 50 nöron neden geride kaldı?
Ad: Arda Mert İnce | No: 363425012
Üç ayarı Backprop_odev1_ogrenci.py ile aynı kurulumla yeniden eğitir, hatanın gidişini yazdırır.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import keras
from keras import layers, initializers

SEED, EPOCHS = 12, 300
p = np.linspace(-2, 2, 81).reshape(-1, 1).astype("float32")
t = (1.0 + np.sin(np.pi * p / 4.0)).astype("float32")


def baslatici(ad):
    if ad == "normal":
        return initializers.RandomNormal(mean=0.0, stddev=1.0, seed=SEED)
    return initializers.RandomUniform(minval=-1.0, maxval=1.0, seed=SEED)


class Kayit(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.mse = []

    def on_epoch_end(self, epoch, logs=None):
        self.mse.append(float(np.mean((t - self.model(p, training=False).numpy()) ** 2)))


def egit(optimizer, dagilim, katman, noron):
    keras.utils.set_random_seed(SEED)
    m = keras.Sequential([keras.Input(shape=(1,))])
    for _ in range(katman):
        m.add(layers.Dense(noron, activation="tanh", kernel_initializer=baslatici(dagilim),
                           bias_initializer=baslatici(dagilim)))
    m.add(layers.Dense(1, kernel_initializer=baslatici(dagilim), bias_initializer=baslatici(dagilim)))
    m.compile(optimizer=optimizer(learning_rate=0.1), loss="mse")
    k = Kayit()
    m.fit(p, t, epochs=EPOCHS, batch_size=len(p), verbose=0, callbacks=[k], shuffle=False)
    return np.array(k.mse)


for ad, ayar in [("RMSProp", (keras.optimizers.RMSprop, "normal", 1, 2)),
                 ("10 katman", (keras.optimizers.Adam, "uniform", 10, 2)),
                 ("50 nöron", (keras.optimizers.Adam, "uniform", 1, 50))]:
    mse = egit(*ayar)
    print(f"{ad}: R² = {1 - mse[-1] / np.var(t):.4f} | en büyük MSE = {mse.max():.3f}")
    print("  son 6 epoch MSE:", np.round(mse[-6:], 5))
