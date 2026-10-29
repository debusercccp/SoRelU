"""Attivazione razionale apprendibile (Padé Activation Unit, versione "safe").

    f(x) = P(x) / Q(x),   P(x) = a_0 + a_1 x + ... + a_m x^m
                          Q(x) = 1 + |b_1| |x| + ... + |b_n| |x|^n

Q >= 1, quindi niente poli. Coefficienti condivisi da tutto il layer e inizializzati
approssimando la ReLU su [-3, 3], come in Molina et al. 2019 (PAU, grado (5,4)) e
Boullé et al. 2020 (rational networks, grado (3,2)).
"""

import gpu  # prima di tensorflow: abilita la GPU
import numpy as np
import tensorflow as tf

_INIT = {}


def _poly(c, x):
    # Horner, c in ordine crescente di grado
    y = c[-1]
    for k in range(c.shape[0] - 2, -1, -1):
        y = y * x + c[k]
    return y


def _rational(a, b, x):
    ax = tf.abs(x)
    q = 1.0 + _poly(tf.concat([[0.0], tf.abs(b)], 0), ax)
    return _poly(a, x) / q


def relu_init(m, n, steps=6000):
    """Coefficienti (a, b) che approssimano la ReLU su [-3, 3]; calcolati una volta."""
    if (m, n) not in _INIT:
        x = tf.constant(np.linspace(-3, 3, 1000, dtype=np.float32))
        y = tf.nn.relu(x)
        a = tf.Variable(np.r_[0.0, 0.5, np.full(m - 1, 0.1)].astype(np.float32))
        b = tf.Variable(np.full(n, 0.1, np.float32))
        opt = tf.keras.optimizers.Adam(1e-2)

        @tf.function
        def step():
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((_rational(a, b, x) - y) ** 2)
            opt.apply_gradients(zip(tape.gradient(loss, [a, b]), [a, b]))
            return loss

        for _ in range(steps):
            loss = step()
        _INIT[(m, n)] = (a.numpy(), b.numpy(), float(loss))
    return _INIT[(m, n)]


class Rational(tf.keras.layers.Layer):
    def __init__(self, m=5, n=4, **kwargs):
        super().__init__(**kwargs)
        self.m, self.n = m, n

    def build(self, input_shape):
        a0, b0, _ = relu_init(self.m, self.n)
        self.a = self.add_weight(name="a", shape=(self.m + 1,),
                                 initializer=tf.constant_initializer(a0))
        self.b = self.add_weight(name="b", shape=(self.n,),
                                 initializer=tf.constant_initializer(b0))

    def call(self, x):
        return _rational(tf.cast(self.a, x.dtype), tf.cast(self.b, x.dtype), x)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"m": self.m, "n": self.n})
        return cfg


class PAU(Rational):
    def __init__(self, **kwargs):
        kwargs.setdefault("m", 5)
        kwargs.setdefault("n", 4)
        super().__init__(**kwargs)


class Rational32(Rational):
    def __init__(self, **kwargs):
        kwargs.setdefault("m", 3)
        kwargs.setdefault("n", 2)
        super().__init__(**kwargs)


if __name__ == "__main__":
    for m, n in [(5, 4), (3, 2)]:
        a, b, loss = relu_init(m, n)
        print(f"({m},{n}) MSE vs ReLU su [-3,3]: {loss:.2e}  a={np.round(a, 4)}  b={np.round(b, 4)}")
