import math
import gpu  # noqa: F401  (prima di tensorflow: abilita la GPU)
import tensorflow as tf

E = math.e
E2 = E * E
INV_SQRT_E = 1.0 / math.sqrt(E)


@tf.function(jit_compile=True)
def _sorelu_fwd(x, scale, eps):
    r = tf.nn.relu(x)
    g = tf.sqrt((r + E2) / (r + eps))
    return scale * r * g


@tf.function(jit_compile=True)
def _sorelu_bwd(x, scale, eps, dy):
    # Derivate in forma chiusa (u = r + e^2, v = r + eps, g = sqrt(u/v)):
    #   df/dx     = scale * g * (1 + r*(eps - e^2) / (2*u*v))   per x > 0, 0 altrimenti
    #   df/deps   = -scale * r * g / (2*v)
    #   df/dscale = r * g
    r = tf.nn.relu(x)
    u = r + E2
    v = r + eps
    g = tf.sqrt(u / v)
    rg = r * g
    dx = tf.where(x > 0, scale * g * (1.0 + r * (eps - E2) / (2.0 * u * v)), 0.0)
    dscale = tf.reduce_sum(dy * rg)
    deps = tf.reduce_sum(dy * (-0.5 * scale) * rg / v)
    return dy * dx, dscale, deps


@tf.custom_gradient
def sorelu(x, scale, eps):
    """f(x) = scale * relu(x) * sqrt((relu(x) + e^2) / (relu(x) + eps)).

    Forward e backward sono ciascuno un singolo kernel XLA fuso; per il
    backward si salva solo x (non i 5-6 tensori intermedi dell'autodiff).
    """
    y = _sorelu_fwd(x, scale, eps)

    def grad(dy):
        return _sorelu_bwd(x, scale, eps, dy)

    return y, grad


class SoReLu(tf.keras.layers.Layer):
    """Versione ottimizzata di SoReLu.SoReLu, numericamente equivalente.

    f(x) = alpha * relu(x) * sqrt((relu(x) + e^2) / (e * (relu(x) + eps)))
         = (alpha / sqrt(e)) * relu(x) * sqrt((relu(x) + e^2) / (relu(x) + eps))

    Stessi pesi (alpha, raw_eps) e stessa config dell'originale, quindi i
    checkpoint sono intercambiabili.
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
        # Operazioni scalari: costano zero rispetto al tensore
        dtype = x.dtype
        scale = tf.cast(self.alpha * INV_SQRT_E, dtype)
        eps = tf.cast(tf.nn.softplus(self.raw_eps) + 1e-6, dtype)
        return sorelu(x, scale, eps)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"alpha_init": self.alpha_init, "eps_init": self.eps_init})
        return cfg
