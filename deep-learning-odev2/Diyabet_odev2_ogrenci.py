"""
Ödev 2: Diyabet tahmini DNN - model değişikliklerinin performansa etkisi
Ad: Arda Mert İnce | No: 363425012
Hocanın örnek kodu (deep1.py) temel alınmıştır; her denemede yalnızca ilgili ayar değiştirilir.
Sabit: 128-64-32 ReLU + Dropout(0.2), Adam, 10 epoch, batch 64, validation_split=0.2, eşik 0.5, seed 42
Kullanım: python odev2.py <csv> <cikti_klasoru>
"""
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, roc_auc_score, ConfusionMatrixDisplay
import keras
from keras import layers

CSV, CIKTI = sys.argv[1], sys.argv[2]
os.makedirs(f"{CIKTI}/grafikler", exist_ok=True)
os.makedirs(f"{CIKTI}/sonuclar", exist_ok=True)
SEED, EPOCHS, BATCH = 42, 10, 64
df = pd.read_csv(CSV)


def veri(drop_first=True):
    e = pd.get_dummies(df, columns=["gender", "smoking_history"], drop_first=drop_first)
    X = e.drop(columns=["diabetes"]).values.astype(np.float32)
    y = e["diabetes"].values.astype(np.float32)
    return X, y


def model_kur(girdi, cikis="sigmoid", loss="binary_crossentropy"):
    keras.utils.set_random_seed(SEED)
    n_out = 2 if cikis == "softmax2" else 1
    act = "softmax" if cikis.startswith("softmax") else "sigmoid"
    m = keras.Sequential([
        layers.Input(shape=(girdi,)),
        layers.Dense(128, activation="relu"), layers.Dropout(0.2),
        layers.Dense(64, activation="relu"), layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(n_out, activation=act),
    ])
    m.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
    return m


def olcutler(y, p):
    yb = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yb, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    try:
        auc = roc_auc_score(y, p)
    except ValueError:
        auc = float("nan")
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), Accuracy=(tn + tp) / len(y),
                Precision=prec, Recall=rec, Specificity=spec, F1=f1, AUC=auc)


def egit_tahmin(Xtr, ytr, Xte, cikis="sigmoid", loss="binary_crossentropy"):
    m = model_kur(Xtr.shape[1], cikis, loss)
    h = m.fit(Xtr, ytr, epochs=EPOCHS, batch_size=BATCH, validation_split=0.2, verbose=0)
    p = m.predict(Xte, verbose=0, batch_size=2048)
    p = p[:, 1] if p.shape[1] == 2 else p.ravel()
    return h.history, p


def tek_deneme(ad, drop_first=True, scale=True, cikis="sigmoid", loss="binary_crossentropy"):
    X, y = veri(drop_first)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    if scale:
        s = StandardScaler(); Xtr = s.fit_transform(Xtr); Xte = s.transform(Xte)
    hl = loss
    if cikis == "softmax2":
        loss = "sparse_categorical_crossentropy"
    h, p = egit_tahmin(Xtr, ytr, Xte, cikis, loss)
    return h, yte, p


def kfold_deneme():
    X, y = veri(True)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    P = np.zeros(len(y)); fold = []
    h0 = None
    for i, (a, b) in enumerate(skf.split(X, y), 1):
        s = StandardScaler(); Xa = s.fit_transform(X[a]); Xb = s.transform(X[b])
        h, p = egit_tahmin(Xa, y[a], Xb)
        P[b] = p
        fold.append(dict(fold=i, **olcutler(y[b], p)))
        if h0 is None: h0 = h
        print("  fold", i, f"F1={fold[-1]['F1']:.4f}", flush=True)
    return h0, y, P, fold


DENEMELER = [
    ("0_Orijinal", dict()),
    ("1_drop_first_False", dict(drop_first=False)),
    ("2_5Fold_KFold", "kfold"),
    ("3_Scaler_Yok", dict(scale=False)),
    ("4_Softmax_cikis_1_noron", dict(cikis="softmax")),
    ("5_Loss_MSE", dict(loss="mse")),
    ("EK_Softmax_2_noron_sparse_CE", dict(cikis="softmax2")),
]
rows, fold_rows = [], []
for ad, kw in DENEMELER:
    print(ad, flush=True)
    if kw == "kfold":
        h, y, p, fold = kfold_deneme()
        fold_rows += [dict(deneme=ad, **f) for f in fold]
    else:
        h, y, p = tek_deneme(ad, **kw)
    o = olcutler(y, p)
    rows.append(dict(deneme=ad, **o))
    print(f"  {ad}: " + " ".join(f"{k}={v:.4f}" for k, v in o.items() if isinstance(v, float)), o["TN"], o["FP"], o["FN"], o["TP"], flush=True)
    cm = confusion_matrix(y, (p >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    ax[0].plot(h["loss"], label="Eğitim Kaybı"); ax[0].plot(h["val_loss"], "--", label="Doğrulama Kaybı")
    ax[0].set(title=f"{ad} - Kayıp", xlabel="Epoch", ylabel="Loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ConfusionMatrixDisplay(cm, display_labels=["Diyabet Yok (0)", "Diyabet Var (1)"]).plot(
        ax=ax[1], cmap="Blues", colorbar=False, values_format="d")
    ax[1].set_title(f"{ad} - Karmaşıklık Matrisi"); ax[1].grid(False)
    fig.tight_layout(); fig.savefig(f"{CIKTI}/grafikler/{ad}.png", dpi=130); plt.close(fig)

pd.DataFrame(rows).to_csv(f"{CIKTI}/sonuclar/odev2_karsilastirma.csv", index=False)
if fold_rows:
    pd.DataFrame(fold_rows).to_csv(f"{CIKTI}/sonuclar/kfold_fold_bazinda.csv", index=False)
print("BITTI")
