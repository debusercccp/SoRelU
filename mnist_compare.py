import time
import gpu  # prima di tensorflow: abilita la GPU
import numpy as np, tensorflow as tf
from SoReLu_fast import SoReLu

gpu.describe()

(xtr, ytr), (xte, yte) = tf.keras.datasets.mnist.load_data()
xtr, xte = xtr / 255.0, xte / 255.0

def make(act):
    return tf.keras.Sequential([
        tf.keras.Input((28, 28)), tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128), act(),
        tf.keras.layers.Dense(64), act(),
        tf.keras.layers.Dense(10),
    ])

for seed in [0, 1, 2]:
    for name, act in [("ReLU", tf.keras.layers.ReLU), ("SoReLu", SoReLu)]:
        tf.keras.utils.set_random_seed(seed)
        m = make(act)
        m.compile(optimizer="adam",
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
        t0 = time.perf_counter()
        m.fit(xtr, ytr, epochs=5, batch_size=128, verbose=0)
        dt = time.perf_counter() - t0
        loss, acc = m.evaluate(xte, yte, verbose=0)
        extra = ""
        if name == "SoReLu":
            ps = [(l.alpha.numpy(), tf.nn.softplus(l.raw_eps).numpy()) for l in m.layers if isinstance(l, SoReLu)]
            extra = " | " + ", ".join(f"alpha={a:.3f} eps={e:.3f}" for a, e in ps)
        print(f"seed={seed} {name:12s} acc={acc:.4f} loss={loss:.4f} train={dt:5.1f}s{extra}", flush=True)
