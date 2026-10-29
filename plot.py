import math
import numpy as np
import gpu  # noqa: F401  (prima di tensorflow: abilita la GPU)
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from SoReLu_fast import E2, INV_SQRT_E, sorelu

E = math.e
ALPHA = math.sqrt(E)


def f_and_grads(x, eps, alpha=ALPHA):
    """Valori, derivata prima e seconda della funzione reale: la prima dal backward
    custom di SoReLu_fast, la seconda derivando a sua volta quel backward."""
    x = tf.constant(x, tf.float32)
    with tf.GradientTape() as outer:
        outer.watch(x)
        with tf.GradientTape() as inner:
            inner.watch(x)
            y = sorelu(x, tf.constant(alpha * INV_SQRT_E), tf.constant(eps, tf.float32))
        dy = inner.gradient(y, x)
    d2y = outer.gradient(dy, x)
    return y.numpy(), dy.numpy(), d2y.numpy()


def f2_formula(x, eps, s=ALPHA * INV_SQRT_E):
    """f''(x) in forma chiusa, come nel README (solo x > 0)."""
    return s * (eps - E2) * (x * (E2 + 3 * eps) + 4 * E2 * eps) / (
        4 * (x + E2) ** 1.5 * (x + eps) ** 2.5
    )


def param_grads_formula(x, eps, alpha=ALPHA):
    """df/deps, d2f/deps2 e df/dalpha in forma chiusa, come nel README."""
    s = alpha * INV_SQRT_E
    r = np.maximum(x, 0.0)
    d_eps = -0.5 * s * r * np.sqrt(r + E2) * (r + eps) ** -1.5
    d2_eps = 0.75 * s * r * np.sqrt(r + E2) * (r + eps) ** -2.5
    d_alpha = INV_SQRT_E * r * np.sqrt((r + E2) / (r + eps))
    return d_eps, d2_eps, d_alpha


def param_grads_tf(xv, eps, alpha=ALPHA):
    """Le stesse derivate in un punto, derivando l'implementazione di SoReLu_fast.
    eps e alpha sono scalari condivisi, quindi si va un punto alla volta."""
    eps = tf.Variable(eps, dtype=tf.float32)
    alpha = tf.Variable(alpha, dtype=tf.float32)
    with tf.GradientTape() as outer:
        with tf.GradientTape() as inner:
            y = sorelu(tf.constant(xv, tf.float32), alpha * INV_SQRT_E, eps)
        d_eps, d_alpha = inner.gradient(y, [eps, alpha])
    d2_eps = outer.gradient(d_eps, eps)
    return float(d_eps), float(d2_eps), float(d_alpha)


def relu(x):
    return np.maximum(x, 0.0)


x = np.linspace(-5, 10, 3001)
# eps = 10 > e^2: unico caso convesso (f'' > 0)
eps_values = [0.1, 0.5, 1.0, E, 5.0, 10.0]
colors = {eps: f"C{i}" for i, eps in enumerate(eps_values)}
curves = {eps: f_and_grads(x, eps) for eps in eps_values}

param_curves = {eps: param_grads_formula(x, eps) for eps in eps_values}
# Le derivate rispetto ai parametri sono disegnate dalla formula: controllo in alcuni
# punti che coincidano con quelle dell'implementazione
names = ("df/deps", "d2f/deps2", "df/dalpha")
for eps, formula in param_curves.items():
    for i in np.linspace(0, len(x) - 1, 16).astype(int):
        for name, a, b in zip(names, param_grads_tf(x[i], eps), (f[i] for f in formula)):
            assert abs(a - b) <= 1e-4 * abs(b) + 1e-6, f"{name} diversa per eps={eps}, x={x[i]}: {a} vs {b}"

fig, axes = plt.subplots(2, 4, figsize=(26, 11))
axes = axes.ravel()


def panel(ax, title, ylabel):
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)


# 1) Funzione vs ReLU, al variare di eps
ax = axes[0]
ax.plot(x, relu(x), "k--")
for eps, (y, _, _) in curves.items():
    ax.plot(x, y, color=colors[eps])
panel(ax, "SoReLu vs ReLU (alpha = sqrt(e), scale = 1)", "f(x)")

# 2) Derivata esatta, dal gradiente custom di SoReLu_fast
ax = axes[1]
ax.plot(x, (x > 0).astype(float), "k--")
for eps, (_, dy, _) in curves.items():
    ax.plot(x, dy, color=colors[eps])
ax.set_ylim(-0.2, 3)
panel(ax, "Derivata prima (gradiente custom)", "f'(x)")

# 3) Derivata seconda, derivando il gradiente custom (scala symlog: varia di ordini
#    di grandezza vicino a 0 e cambia segno per eps > e^2)
ax = axes[2]
ax.axhline(0.0, color="k", ls="--", lw=1)
xpos = x > 0
for eps, (_, _, d2y) in curves.items():
    ax.plot(x, d2y, color=colors[eps])
    err = np.max(np.abs(d2y[xpos] - f2_formula(x[xpos], eps)) / (np.abs(f2_formula(x[xpos], eps)) + 1e-3))
    assert err < 1e-3, f"f'' diversa dalla formula del README per eps={eps}: errore {err:.1e}"
ax.set_yscale("symlog", linthresh=1e-3)
panel(ax, "Derivata seconda (escluso il delta in x = 0)", "f''(x)")

# 4) Il solo fattore radicale g(x) per x > 0 (1/sqrt(e) e' raccolto in scale)
ax = axes[3]
xp = np.linspace(0.001, 20, 2000)
for eps in eps_values:
    ax.plot(xp, np.sqrt((xp + E2) / (xp + eps)), color=colors[eps])
ax.axhline(1.0, color="gray", ls=":")
panel(ax, "Fattore radicale g(x) = sqrt((x+e^2)/(x+eps)), x > 0", "g(x)")

# 5) Derivata rispetto ad alpha: f/alpha, sempre >= 0 (lineare in alpha: d2f/dalpha2 = 0)
ax = axes[4]
for eps, (_, _, d_alpha) in param_curves.items():
    ax.plot(x, d_alpha, color=colors[eps])
panel(ax, "Derivata rispetto ad alpha (= f / alpha)", "df/dalpha")

# 6) Derivata rispetto a eps: sempre <= 0, alzare eps abbassa la curva
ax = axes[5]
for eps, (d_eps, _, _) in param_curves.items():
    ax.plot(x, d_eps, color=colors[eps])
ax.set_yscale("symlog", linthresh=1e-3)
panel(ax, "Derivata rispetto a eps", "df/deps")

# 7) Derivata seconda rispetto a eps: sempre >= 0
ax = axes[6]
for eps, (_, d2_eps, _) in param_curves.items():
    ax.plot(x, d2_eps, color=colors[eps])
ax.set_yscale("symlog", linthresh=1e-3)
panel(ax, "Derivata seconda rispetto a eps", "d2f/deps2")

# 8) Legenda comune: i colori di eps sono gli stessi in tutti i pannelli
ax = axes[7]
ax.axis("off")
handles = [Line2D([], [], color=colors[eps], lw=2, label=f"eps = {eps:.2f}") for eps in eps_values]
handles += [
    Line2D([], [], color="k", ls="--", label="ReLU (e sue derivate)"),
    Line2D([], [], color="gray", ls=":", label="limite di g(x)"),
]
ax.legend(handles=handles, loc="center", fontsize=14, frameon=False,
          title="alpha = sqrt(e), scale = 1", title_fontsize=14)

plt.tight_layout()
plt.savefig("sorelu_plot.png", dpi=150)
print("Salvato sorelu_plot.png")
