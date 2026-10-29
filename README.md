# SoReLu

Funzione di attivazione per TensorFlow/Keras: una ReLU modulata da un fattore
radicale, con due parametri apprendibili (`alpha`, `eps`).

$$
f(x) = \alpha r \sqrt{\frac{r + e^2}{e (r + \varepsilon)}}
     = s r \sqrt{\frac{r + e^2}{r + \varepsilon}},
\qquad r = \max(0, x), \quad s = \frac{\alpha}{\sqrt{e}}
$$

$$
f'(x) = s \sqrt{\frac{r + e^2}{r + \varepsilon}}
        \left( 1 + \frac{r (\varepsilon - e^2)}{2 (r + e^2)(r + \varepsilon)} \right)
        \quad \text{per } x > 0, \qquad f'(x) = 0 \quad \text{per } x \le 0
$$

$$
f''(x) = \frac{s (\varepsilon - e^2) \big( r (e^2 + 3\varepsilon) + 4 e^2 \varepsilon \big)}
              {4 (r + e^2)^{3/2} (r + \varepsilon)^{5/2}}
\quad \text{per } x > 0, \qquad f''(x) = 0 \quad \text{per } x < 0
$$

Il segno dipende solo da $\varepsilon - e^2$: per $\varepsilon < e^2$ la funzione è
concava sulla parte positiva (la pendenza scende da $s e /\sqrt{\varepsilon}$ verso
$s$), per $\varepsilon > e^2$ è convessa, e per $\varepsilon = e^2$ si ha
$f(x) = s \cdot \mathrm{relu}(x)$ esattamente. In $x = 0$ la derivata prima salta
da $0$ a $s e /\sqrt{\varepsilon}$, quindi $f''$ ha lì un termine
$\frac{s e}{\sqrt{\varepsilon}} \delta(x)$, come la ReLU.

$$
\frac{\partial f}{\partial \varepsilon}
  = -\frac{s r}{2 (r + \varepsilon)} \sqrt{\frac{r + e^2}{r + \varepsilon}}
  = -\frac{s r \sqrt{r + e^2}}{2 (r + \varepsilon)^{3/2}}
$$

Sempre $\le 0$: aumentare $\varepsilon$ abbassa la curva, ed è nullo per $x \le 0$.
Il parametro allenato è $\varepsilon_{\text{raw}}$, con
$\varepsilon = \mathrm{softplus}(\varepsilon_{\text{raw}}) + 10^{-6}$, quindi
nel gradiente compare anche
$\partial \varepsilon / \partial \varepsilon_{\text{raw}} = \sigma(\varepsilon_{\text{raw}})$.

$$
\frac{\partial^2 f}{\partial \varepsilon^2}
  = \frac{3 s r \sqrt{r + e^2}}{4 (r + \varepsilon)^{5/2}}
$$

Sempre $\ge 0$: $f$ è convessa in $\varepsilon$, quindi l'effetto di abbassamento si
attenua man mano che $\varepsilon$ cresce.

$$
\frac{\partial f}{\partial \alpha}
  = r \sqrt{\frac{r + e^2}{e (r + \varepsilon)}}
  = \frac{r}{\sqrt{e}} \sqrt{\frac{r + e^2}{r + \varepsilon}}
  = \frac{f(x)}{\alpha}
$$

Sempre $\ge 0$ e nullo per $x \le 0$: $\alpha$ scala tutta la parte positiva.

$$
\frac{\partial f}{\partial s}
  = r \sqrt{\frac{r + e^2}{r + \varepsilon}}
  = \frac{f(x)}{s},
\qquad
\frac{\partial f}{\partial \alpha} = \frac{1}{\sqrt{e}} \frac{\partial f}{\partial s}
$$

È il gradiente `dscale` calcolato in `SoReLu_fast.py`; il passaggio ad $\alpha$ è solo
il fattore $1/\sqrt{e}$ di $s = \alpha/\sqrt{e}$.

Nel codice $s$ si chiama `scale` ed $\varepsilon$ si chiama `eps`.

- `x ≤ 0`: uscita 0, come la ReLU.
- vicino a `0⁺`: pendenza `scale · e/√eps` (≈ 2,72 con i valori iniziali), quindi
  gli input positivi piccoli vengono amplificati.
- `x → ∞`: pendenza `scale`, ma la curva resta sopra la ReLU di
  `scale · (e² − eps)/2` (≈ +3,2 con `eps = 1`).
- `alpha` parte da `√e` (`scale = 1`); `eps` passa da una softplus, quindi resta > 0
  (minimo `1e-6`).

![SoReLu, derivate rispetto a x, alpha ed eps, fattore radicale](sorelu_plot.png)

## File

| File | Contenuto |
|---|---|
| `SoReLu.py` | Implementazione originale (`SoReLu`), con un test rapido su MNIST |
| `SoReLu_fast.py` | Versione ottimizzata, numericamente equivalente: stessi pesi e config, checkpoint intercambiabili |
| `gpu.py` | Autodetector di GPU: rende disponibili a TensorFlow le librerie CUDA del venv |
| `plot.py` | Genera `sorelu_plot.png`: funzione, derivate prima e seconda rispetto a `x`, derivate rispetto ad `alpha` e a `eps`, fattore radicale; controlla che coincidano con le formule sopra |
| `mnist_compare.py` | Confronto ReLU vs `SoReLu` ottimizzata su MNIST, 3 seed × 5 epoche |
| `examples.py` | Esempi in cui la `SoReLu` aiuta e in cui no, contro ReLU e attivazioni razionali (vedi [Esempi](#esempi)) |
| `rational.py` | Attivazioni razionali apprendibili per Keras (`PAU`, `Rational32`), usate come confronto |

## Installazione

Il venv è in `SoReLu/` (Python 3.12):

```bash
uv venv SoReLu --python 3.12
VIRTUAL_ENV=$PWD/SoReLu uv pip install "tensorflow[and-cuda]==2.21.0" matplotlib
```

`[and-cuda]` installa le librerie CUDA/cuDNN come pacchetti pip; serve solo il driver
NVIDIA di sistema. Senza GPU basta `tensorflow`.

## Uso

```python
import tensorflow as tf
from SoReLu_fast import SoReLu

model = tf.keras.Sequential([
    tf.keras.Input((28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128), SoReLu(),
    tf.keras.layers.Dense(10),
])
```

Parametri: `SoReLu(alpha_init=sqrt(e), eps_init=1.0)`.

Per la funzione nuda, senza layer: `sorelu(x, scale, eps)` da `SoReLu_fast`.

```bash
SoReLu/bin/python plot.py            # rigenera il grafico
SoReLu/bin/python mnist_compare.py   # confronto su MNIST
```

## GPU

Con `tensorflow[and-cuda]` TensorFlow non trova da solo `libcusolver.so.11` e salta la
GPU (`Skipping registering GPU devices...`). Ci sono due rimedi, già attivi entrambi:

- **`gpu.py`**: precarica le librerie CUDA da `site-packages/nvidia/*/lib`. Funziona
  anche lanciando `SoReLu/bin/python` senza attivare il venv. Va importato **prima** di
  `tensorflow`; `SoReLu.py`, `SoReLu_fast.py`, `plot.py` e `mnist_compare.py` lo fanno
  già. `gpu.describe()` stampa il dispositivo in uso. Se non c'è una GPU NVIDIA non fa
  nulla e TensorFlow usa la CPU.
- **`SoReLu/bin/activate`**: aggiunge le stesse cartelle a `LD_LIBRARY_PATH`
  (`deactivate` lo ripristina). Utile per codice che non importa `gpu.py`. Se il venv
  viene ricreato questa modifica si perde.

Per forzare la CPU: `CUDA_VISIBLE_DEVICES=-1`.

## Ottimizzazione (`SoReLu_fast.py`)

1. Costanti raccolte: `1/√e` finisce nello scalare `scale`, una sola radice e una
   divisione per elemento.
2. Forward e backward compilati con XLA (`jit_compile=True`): un kernel fuso ciascuno,
   invece di ~6 operazioni separate che rileggono il tensore.
3. Gradiente scritto a mano (`tf.custom_gradient`): nel backward si salva solo `x`
   e il resto si ricalcola.

   ```
   df/dx     = scale · g · (1 + r(eps − e²) / (2(r + e²)(r + eps)))   per x > 0
   df/deps   = −scale · r · g / (2(r + eps))
   df/dscale = r · g                       con g = sqrt((r + e²)/(r + eps))
   ```

Misure su CPU, tensore 4096×1024:

| | forward | forward + backward |
|---|---|---|
| originale | 13,6 ms | 38,7 ms |
| ottimizzata | 2,2 ms | 15,2 ms |
| `relu` pura | 2,0 ms | — |

Valori e gradienti coincidono con l'originale (errore relativo ~2·10⁻⁵ rispetto a un
riferimento float64).

## Risultati su MNIST

MLP 784-128-64-10, Adam, 5 epoche, batch 128, GPU Quadro T2000:

| seed | ReLU acc / loss | SoReLu acc / loss |
|---|---|---|
| 0 | 0,9730 / 0,089 | 0,9689 / 0,108 |
| 1 | 0,9766 / 0,077 | 0,9739 / 0,087 |
| 2 | 0,9749 / 0,081 | 0,9710 / 0,102 |

La ReLU è avanti di 0,3–0,4 punti; i tempi sono simili (13–16 s). Su GPU i risultati
non sono deterministici e cambiano un po' a ogni esecuzione: in una seconda prova il
seed 0 ha dato 0,9718 (ReLU) contro 0,9723 (SoReLu). Durante il training `alpha`
sale a ~1,99 (`scale` ≈ 1,2) ed `eps` scende a ~0,83–0,88.

## Esempi

`SoReLu/bin/python examples.py` (circa 20–25 minuti su GPU). Media su 3 seed.

Oltre alla ReLU, la SoReLu è confrontata con due attivazioni razionali apprendibili
(`rational.py`), cioè la famiglia nota più vicina alla sua forma:

$$
f(x) = \frac{a_0 + a_1 x + \dots + a_m x^m}{1 + |b_1| |x| + \dots + |b_n| |x|^n}
$$

con il denominatore "safe" di PAU (sempre $\ge 1$, niente poli), coefficienti condivisi
nel layer e inizializzati approssimando la ReLU su $[-3, 3]$:

- **PAU(5,4)**: grado di Molina et al. 2019 (*Padé Activation Units*), 10 parametri per layer;
- **Rational(3,2)**: grado di Boullé et al. 2020 (*Rational neural networks*), 6 parametri.

La SoReLu ne ha 2. Il pacchetto `rational-activations` esiste solo per PyTorch, quindi
qui c'è un'implementazione Keras equivalente.

| Esempio | ReLU | SoReLu | PAU(5,4) | Rational(3,2) |
|---|---|---|---|---|
| Regressione `y = √x`, 1 strato da 8 (MSE) | 1,1e-3 | 3,6e-4 | **7,5e-5** | 1,6e-4 |
| Regressione `y = x^0.3 + 0.5x`, 1 strato da 8 (MSE) | 3,8e-3 | 3,3e-4 | **2,8e-4** | 5,6e-4 |
| California housing, 1 strato da 16 (MSE test) | 0,333 | 0,319 | **0,312** | 0,331 |
| California housing, 2 strati da 64 (MSE test) | **0,267** | 0,285 | 0,274 | 0,269 |
| MNIST con input ×0,01 e SGD (accuratezza) | **0,268** | 0,200 | 0,230 | 0,180 |
| MLP a 12 strati senza normalizzazione (accuratezza) | 0,958 | 0,953 | **0,960** | 0,958 |

- Nelle regressioni "a radice" l'errore cala soprattutto vicino a 0 (per `x < 0,25`:
  8,0e-3 → 2,9e-3 e 3,7e-2 → 4,0e-3): la forma della SoReLu somiglia già a quella
  della funzione da imparare, quindi bastano meno neuroni.
- Su California housing il vantaggio c'è con la rete piccola e sparisce con quella
  più grande, che riesce ad approssimare la stessa forma anche con la ReLU.
- Con input molto piccoli la maggiore pendenza vicino a 0 non aiuta: con SGD il
  training è più instabile.
- Nella rete profonda le attivazioni dell'ultimo strato sono più grandi (media 1,77
  contro 1,33): è lo spostamento verso l'alto che si accumula. Con PAU sono 1,14 e con
  Rational(3,2) 0,90.

Contro le razionali:

- **PAU(5,4) batte la SoReLu in tutti e sei gli esempi.** Su `√x` l'errore è 5 volte
  più basso (anche vicino a 0: 7,8e-4 contro 2,9e-3); su `x^0.3 + 0.5x` e su
  California housing piccolo il vantaggio è piccolo (pari su un seed su tre in
  `x^0.3 + 0.5x`).
- **Rational(3,2)**, con 6 parametri, batte la SoReLu su `√x`, sulla rete housing grande
  e sulla rete profonda; perde su `x^0.3 + 0.5x`, su MNIST con input piccoli e su
  housing piccolo, dove un seed su tre va male (0,380).
- Sulla rete housing grande e su MNIST con input piccoli resta davanti la ReLU a tutte
  e tre le attivazioni apprendibili.

## Quando usarla

**Può convenire**
- reti piccole che devono imparare relazioni concave, a radice o a legge di potenza
  con esponente < 1 (saturazioni, rendimenti decrescenti, molte grandezze fisiche);
- quando vuoi che la rete regoli da sola la forma della non linearità tramite `eps`.

**Meglio evitarla, o tenerla sotto controllo**
- reti grandi: il vantaggio sparisce e la ReLU torna avanti;
- input con ampiezza molto piccola: negli esempi è andata peggio, non meglio;
- reti profonde senza normalizzazione: lo spostamento di ~+3 si accumula strato dopo
  strato;
- se `eps` scende molto, la funzione si avvicina a `e·√x` e la derivata in 0 cresce
  fino a ~2700 (con il minimo `1e-6`): rischio di gradienti instabili. Rimedi: alzare
  il minimo di `eps` o usare il gradient clipping;
- se serve un'uscita non nulla per `x < 0`: GELU, SiLU o ELU. Per `x < 0` ha gli stessi
  neuroni "morti" della ReLU.

Sulla classificazione (MNIST) la ReLU basta e avanza; la SoReLu dà il meglio come
attivazione di reti piccole per regressione su dati con andamento concavo.

**Rispetto alle attivazioni razionali**, però, in quel caso d'uso PAU(5,4) fa meglio.
Ha senso preferire la SoReLu solo se contano le sue garanzie di forma: 2 parametri
interpretabili (pendenza asintotica `scale` e curvatura `eps`), uscita sempre nulla per
`x ≤ 0` e crescente per `x > 0` (finché `alpha > 0`). Una razionale apprendibile non
garantisce né l'una né l'altra cosa: la sua forma per `x < 0` e la monotonia dipendono
dai coefficienti imparati. Se conta solo l'errore, conviene PAU.
