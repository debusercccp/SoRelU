"""Esempi: dove la SoReLu aiuta e dove no, contro la ReLU.

1. Regressione di funzioni "a radice" (sqrt, legge di potenza) con una rete minuscola
2. Regressione su dati reali (California housing)
3. MNIST con input di piccola ampiezza e SGD semplice
4. Controesempio: MLP profondo senza normalizzazione
"""

import gpu
import numpy as np
import tensorflow as tf

from SoReLu_fast import SoReLu
from rational import PAU, Rational32

SEEDS = [0, 1, 2]
ACTS = [("ReLU", tf.keras.layers.ReLU), ("SoReLu", SoReLu),
        ("PAU(5,4)", PAU), ("Rational(3,2)", Rational32)]


def mlp(act, inp, hidden, out):
    layers = [tf.keras.Input(inp)]
    for h in hidden:
        layers += [tf.keras.layers.Dense(h), act()]
    layers.append(tf.keras.layers.Dense(out))
    return tf.keras.Sequential(layers)


def report(title, results, fmt):
    print(f"\n## {title}")
    for name, vals in results.items():
        vals = np.array(vals)
        print(f"  {name:14s} " + fmt(vals.mean(0)) + f"   (seed: {', '.join(fmt(v) for v in vals)})")


# 1) Regressione di funzioni con andamento a radice vicino a 0
def example_sqrt_regression():
    x = np.linspace(0, 4, 2000, dtype=np.float32)[:, None]
    targets = {
        "y = sqrt(x)": np.sqrt(x),
        "y = x^0.3 + 0.5x": x ** 0.3 + 0.5 * x,
    }
    near0 = x[:, 0] < 0.25
    for tname, y in targets.items():
        res = {}
        for name, act in ACTS:
            res[name] = []
            for seed in SEEDS:
                tf.keras.utils.set_random_seed(seed)
                m = mlp(act, (1,), [8], 1)
                m.compile(optimizer=tf.keras.optimizers.Adam(1e-2), loss="mse")
                m.fit(x, y, epochs=300, batch_size=256, verbose=0)
                err = (m.predict(x, verbose=0) - y)[:, 0] ** 2
                res[name].append([err.mean(), err[near0].mean()])
        report(f"Regressione {tname}, 1 strato da 8 neuroni — MSE totale / MSE per x<0.25",
               res, lambda v: f"{v[0]:.2e} / {v[1]:.2e}")


# 2) Dati reali: prezzi delle case in California, rete piccola e rete piu' grande
def example_housing():
    (xtr, ytr), (xte, yte) = tf.keras.datasets.california_housing.load_data(
        version="large", test_split=0.2, seed=0
    )
    mu, sd = xtr.mean(0), xtr.std(0)
    xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
    ytr, yte = ytr / 1e5, yte / 1e5
    for hidden in ([16], [64, 64]):
        res = {}
        for name, act in ACTS:
            res[name] = []
            for seed in SEEDS:
                tf.keras.utils.set_random_seed(seed)
                m = mlp(act, (8,), hidden, 1)
                m.compile(optimizer=tf.keras.optimizers.Adam(3e-3), loss="mse", metrics=["mae"])
                m.fit(xtr, ytr, epochs=60, batch_size=256, verbose=0)
                res[name].append(m.evaluate(xte, yte, verbose=0))
        report(f"California housing, strati {hidden}, 60 epoche — MSE / MAE sul test (in 100k$)",
               res, lambda v: f"{v[0]:.4f} / {v[1]:.4f}")


# 3) MNIST con pixel in [0, 0.01] e SGD: i segnali positivi sono piccoli
def example_small_inputs():
    (xtr, ytr), (xte, yte) = tf.keras.datasets.mnist.load_data()
    xtr, xte = xtr / 255.0 * 0.01, xte / 255.0 * 0.01
    res = {}
    for name, act in ACTS:
        res[name] = []
        for seed in SEEDS:
            tf.keras.utils.set_random_seed(seed)
            m = mlp(act, (784,), [128, 64], 10)
            m.compile(optimizer=tf.keras.optimizers.SGD(0.1),
                      loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                      metrics=["accuracy"])
            m.fit(xtr.reshape(-1, 784), ytr, epochs=3, batch_size=128, verbose=0)
            res[name].append([m.evaluate(xte.reshape(-1, 784), yte, verbose=0)[1]])
    report("MNIST con input x0.01 e SGD(0.1), 3 epoche — accuratezza", res, lambda v: f"{v[0]:.4f}")


# 4) Controesempio: 12 strati senza normalizzazione
def example_deep_no_norm():
    (xtr, ytr), (xte, yte) = tf.keras.datasets.mnist.load_data()
    xtr, xte = xtr.reshape(-1, 784) / 255.0, xte.reshape(-1, 784) / 255.0
    res = {}
    for name, act in ACTS:
        res[name] = []
        for seed in SEEDS:
            tf.keras.utils.set_random_seed(seed)
            m = mlp(act, (784,), [64] * 12, 10)
            m.compile(optimizer="adam",
                      loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                      metrics=["accuracy"])
            m.fit(xtr, ytr, epochs=3, batch_size=128, verbose=0)
            acts = xte[:512]
            for layer in m.layers[:-1]:
                acts = layer(acts)
            res[name].append([m.evaluate(xte, yte, verbose=0)[1], float(tf.reduce_mean(acts))])
    report("MLP a 12 strati senza normalizzazione, 3 epoche — accuratezza / media attivazioni ultimo strato",
           res, lambda v: f"{v[0]:.4f} / {v[1]:.2f}")


if __name__ == "__main__":
    gpu.describe()
    example_sqrt_regression()
    example_housing()
    example_small_inputs()
    example_deep_no_norm()
