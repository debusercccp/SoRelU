import math
import gpu  # prima di tensorflow: abilita la GPU
import tensorflow as tf

E = math.e


class SoReLu(tf.keras.layers.Layer):
    """
    f(x) = alpha * relu(x) * sqrt((relu(x) + e^2) / (e * (relu(x) + eps)))

    - x <= 0: output 0 (come ReLU)
    - x > 0 : ReLU modulata dal tuo fattore radicale
              per x -> 0   il fattore vale sqrt(e^2 / (e*eps)) = sqrt(e/eps)
              per x -> inf il fattore tende a 1/sqrt(e)
    - alpha ed eps sono apprendibili (eps resta > 0 grazie a softplus)
    - alpha parte da sqrt(e), cosi' la pendenza per x grandi e' ~1 come ReLU
    """

    def __init__(self, alpha_init=math.sqrt(E), eps_init=1.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha_init = alpha_init
        self.eps_init = eps_init

    def build(self, input_shape):
        self.alpha = self.add_weight(
            name="alpha", shape=(), initializer=tf.constant_initializer(self.alpha_init)
        )
        # softplus inversa, cosi' eps parte esattamente da eps_init
        raw = math.log(math.expm1(self.eps_init))
        self.raw_eps = self.add_weight(
            name="raw_eps", shape=(), initializer=tf.constant_initializer(raw)
        )
        super().build(input_shape)

    def call(self, x):
        eps = tf.nn.softplus(self.raw_eps) + 1e-6
        r = tf.nn.relu(x)
        g = tf.sqrt((r + E**2) / (E * (r + eps)))
        return self.alpha * r * g

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"alpha_init": self.alpha_init, "eps_init": self.eps_init})
        return cfg


if __name__ == "__main__":
    gpu.describe()

    # Test rapido su MNIST: confronto con ReLU
    (xtr, ytr), (xte, yte) = tf.keras.datasets.mnist.load_data()
    xtr, xte = xtr / 255.0, xte / 255.0

    def make(act):
        return tf.keras.Sequential([
            tf.keras.layers.Flatten(input_shape=(28, 28)),
            tf.keras.layers.Dense(128), act(),
            tf.keras.layers.Dense(64), act(),
            tf.keras.layers.Dense(10),
        ])

    for name, act in [("ReLU", tf.keras.layers.ReLU), ("SoReLu", SoReLu)]:
        m = make(act)
        m.compile(
            optimizer="adam",
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )
        m.fit(xtr, ytr, epochs=5, batch_size=128, verbose=0)
        print(name, m.evaluate(xte, yte, verbose=0))
