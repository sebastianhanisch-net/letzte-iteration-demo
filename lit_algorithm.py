"""Lernverfahren für Nullsummenspiele in Matrixform (nur numpy).

Schreibweise: A[i, j] ist, was die Zeile an die Spalte zahlt. Die Zeile (Mischung x) will wenig zahlen, die Spalte (Mischung y) viel kassieren. Der momentane Gewinn je Möglichkeit ist
gx = -A y (Zeile) und gy = Aᵀ x (Spalte). Die Ausbeutbarkeit (Lücke) eines Paares ist max(Aᵀ x) - min(A y): null genau im Gleichgewicht.

Alle Verfahren rechnen im Stapel (B Spiele zugleich; B = 1 in der App). Beide Seiten aktualisieren gleichzeitig, außer bei den ausdrücklich „abwechselnden“ Varianten.
Runde 1 ist der Start, Runde t die Strategie nach t - 1 Schritten; die Lücke wird für die Strategie der Runde gemessen."""

from dataclasses import dataclass

import numpy as np

HEDGE, OPT, OGDA, EG = "hedge", "opt", "ogda", "eg"
RM, RM_ALT, PRM, PRM_ALT = "rm", "rm_alt", "prm", "prm_alt"
STEP_METHODS = (HEDGE, OPT, OGDA, EG)   # brauchen eine Schrittweite
RM_METHODS = (RM, RM_ALT, PRM, PRM_ALT)  # brauchen keine Schrittweite


@dataclass
class Run:
    gap: np.ndarray            # (T, B): Ausbeutbarkeit der Strategie jeder Runde
    path_x: np.ndarray         # (K, B, m): Strategie der Zeile in den ersten K Runden
    path_y: np.ndarray         # (K, B, n): Strategie der Spalte in den ersten K Runden
    avg_rounds: tuple          # Runden, in denen die Durchschnittsstrategie gemessen wurde
    avg_gap: np.ndarray        # (len(avg_rounds), B): Ausbeutbarkeit des Durchschnitts bis zu dieser Runde
    x: np.ndarray              # (B, m): Strategie der letzten Runde
    y: np.ndarray              # (B, n)


def exploitability(A, x, y):
    """Lücke eines Paares: beste Antwort gegen x minus beste Antwort gegen y. Für (m, n) oder Stapel (B, m, n)."""
    A, x, y = np.asarray(A, float), np.asarray(x, float), np.asarray(y, float)
    pay_row = np.matmul(A, y[..., None])[..., 0]      # A y: was die Zeile je Möglichkeit zahlt
    pay_col = np.matmul(x[..., None, :], A)[..., 0, :]   # Aᵀ x: was die Spalte je Möglichkeit kassiert
    return pay_col.max(axis=-1) - pay_row.min(axis=-1)


_max = np.maximum.reduce      # ufunc.reduce ist bei winzigen Feldern deutlich schneller als die Methoden .max() / .sum()
_sum = np.add.reduce


def softmax(logits):
    z = logits - _max(logits, axis=-1, keepdims=True)
    w = np.exp(z)
    return w / _sum(w, axis=-1, keepdims=True)


def _weights(z):
    """softmax für Logits, deren Maximum schon null ist."""
    w = np.exp(z)
    return w / _sum(w, axis=-1, keepdims=True)


def project_simplex(v):
    """Euklidische Projektion jeder Zeile von v (B, k) auf den Simplex (nichtnegativ, Summe 1).

    Für die absteigend sortierten Werte u ist die Schwelle θ das Maximum von (u_1 + … + u_k − 1) / k über alle k."""
    u = np.sort(v, axis=-1)[..., ::-1]
    theta = _max((np.add.accumulate(u, axis=-1) - 1.0) / np.arange(1.0, v.shape[-1] + 1.0), axis=-1, keepdims=True)
    return np.maximum(v - theta, 0.0)


def _normalise(q, uniform):
    """q auf Summe 1 bringen; ist q überall null, gleichverteilt (0/0 = 1/k)."""
    s = q.sum(axis=-1, keepdims=True)
    return np.where(s > 1e-300, q / np.where(s > 1e-300, s, 1.0), uniform)


class _Recorder:
    def __init__(self, A, rounds, path_rounds, avg_rounds):
        B, m, n = A.shape
        self.A = A
        self.gap = np.empty((rounds, B))
        self.k = min(path_rounds, rounds)
        self.path_x = np.empty((self.k, B, m))
        self.path_y = np.empty((self.k, B, n))
        self.avg_rounds = tuple(sorted({t for t in avg_rounds if 1 <= t <= rounds}))
        self.avg_set = set(self.avg_rounds)
        self.avg_gap = np.empty((len(self.avg_rounds), B))
        self.sx = np.zeros((B, m))
        self.sy = np.zeros((B, n))
        self.i = 0

    def step(self, t, x, y, gx, gy):
        """Runde t (ab 1) aufzeichnen; gx = -A y und gy = Aᵀ x sind schon gerechnet: die Lücke ist max(gy) + max(gx)."""
        self.gap[t - 1] = _max(gy, axis=-1) + _max(gx, axis=-1)
        if t <= self.k:
            self.path_x[t - 1] = x
            self.path_y[t - 1] = y
        if self.avg_rounds:
            self.sx += x
            self.sy += y
            if t in self.avg_set:
                self.avg_gap[self.i] = exploitability(self.A, self.sx / t, self.sy / t)
                self.i += 1

    def result(self, x, y):
        return Run(self.gap, self.path_x, self.path_y, self.avg_rounds, self.avg_gap, x, y)


def _gradients(A, x, y):
    gx = -np.matmul(A, y[:, :, None])[:, :, 0]
    gy = np.matmul(x[:, None, :], A)[:, 0, :]
    return gx, gy


def hedge(A, x0, y0, eta, rounds, optimistic=False, path_rounds=0, avg_rounds=()):
    """Hedge (multiplikative Gewichte); optimistisch zählt der letzte Gewinn doppelt (Schritt mit 2·g_t - g_(t-1))."""
    rec = _Recorder(A, rounds, path_rounds, avg_rounds)
    eta = _column(eta, A.shape[0])
    lx, ly = np.log(x0), np.log(y0)
    x, y = x0.copy(), y0.copy()
    gx_old = gy_old = None
    for t in range(1, rounds + 1):
        gx, gy = _gradients(A, x, y)
        rec.step(t, x, y, gx, gy)
        if t == rounds:
            break
        if optimistic:
            if gx_old is None:
                gx_old, gy_old = gx, gy
            lx = lx + eta * (2.0 * gx - gx_old)
            ly = ly + eta * (2.0 * gy - gy_old)
            gx_old, gy_old = gx, gy
        else:
            lx = lx + eta * gx
            ly = ly + eta * gy
        lx = lx - _max(lx, axis=-1, keepdims=True)
        ly = ly - _max(ly, axis=-1, keepdims=True)
        x, y = _weights(lx), _weights(ly)
    return rec.result(x, y)


def extragradient(A, x0, y0, eta, rounds, path_rounds=0, avg_rounds=()):
    """Entropie-Extragradient: erst ein Probeschritt, dann der Schritt vom selben Punkt aus mit dem Gewinn des Probepunkts (zwei Auswertungen je Runde)."""
    rec = _Recorder(A, rounds, path_rounds, avg_rounds)
    eta = _column(eta, A.shape[0])
    lx, ly = np.log(x0), np.log(y0)
    x, y = x0.copy(), y0.copy()
    for t in range(1, rounds + 1):
        gx, gy = _gradients(A, x, y)
        rec.step(t, x, y, gx, gy)
        if t == rounds:
            break
        hx, hy = softmax(lx + eta * gx), softmax(ly + eta * gy)
        kx, ky = _gradients(A, hx, hy)
        lx = lx + eta * kx
        ly = ly + eta * ky
        lx = lx - _max(lx, axis=-1, keepdims=True)
        ly = ly - _max(ly, axis=-1, keepdims=True)
        x, y = _weights(lx), _weights(ly)
    return rec.result(x, y)


def ogda(A, x0, y0, eta, rounds, path_rounds=0, avg_rounds=()):
    """Optimistischer Gradientenabstieg mit Projektion auf den Simplex (zwei Folgen wie bei Wei u. a. 2021):
    gespielt wird z = Π(h + η g_alt), danach h = Π(h + η g(z)). Vor dem ersten Schritt ist g_alt der Gewinn am Start."""
    rec = _Recorder(A, rounds, path_rounds, avg_rounds)
    eta = _column(eta, A.shape[0])
    x, y = x0.copy(), y0.copy()
    hx, hy = x0.copy(), y0.copy()
    gx_old, gy_old = _gradients(A, x, y)
    for t in range(1, rounds + 1):
        gx, gy = _gradients(A, x, y)
        rec.step(t, x, y, gx, gy)
        if t == rounds:
            break
        if t > 1:                                  # h-Schritt mit dem Gewinn der gerade gespielten Strategie
            hx = project_simplex(hx + eta * gx)
            hy = project_simplex(hy + eta * gy)
            gx_old, gy_old = gx, gy
        x = project_simplex(hx + eta * gx_old)
        y = project_simplex(hy + eta * gy_old)
    return rec.result(x, y)


def regret_matching_plus(A, x0, y0, rounds, predictive=False, alternating=False, path_rounds=0, avg_rounds=()):
    """Regret Matching+ (ohne Schrittweite); predictive: der letzte momentane Regret als Vorhersage (Predictive RM+).
    alternating: die Spalte sieht schon die neue Mischung der Zeile."""
    rec = _Recorder(A, rounds, path_rounds, avg_rounds)
    B, m, n = A.shape
    ux, uy = np.full((B, m), 1.0 / m), np.full((B, n), 1.0 / n)
    x, y = x0.copy(), y0.copy()
    qx, qy = np.zeros((B, m)), np.zeros((B, n))
    for t in range(1, rounds + 1):
        gx, gy = _gradients(A, x, y)
        rec.step(t, x, y, gx, gy)
        if t == rounds:
            break
        rx = gx - (x * gx).sum(axis=-1, keepdims=True)
        qx = np.maximum(qx + rx, 0.0)
        x_new = _normalise(np.maximum(qx + rx, 0.0) if predictive else qx, ux)
        if alternating:
            gy = np.matmul(x_new[:, None, :], A)[:, 0, :]
        ry = gy - (y * gy).sum(axis=-1, keepdims=True)
        qy = np.maximum(qy + ry, 0.0)
        y = _normalise(np.maximum(qy + ry, 0.0) if predictive else qy, uy)
        x = x_new
    return rec.result(x, y)


def _column(eta, batch):
    """Schrittweite als Spalte (B, 1): eine Zahl für alle Spiele oder eine je Spiel."""
    return np.broadcast_to(np.asarray(eta, float).reshape(-1, 1), (batch, 1))


def run(method, A, x0, y0, rounds, eta=None, path_rounds=0, avg_rounds=()):
    """Ein Verfahren auf einem Spiel (m, n) oder Stapel (B, m, n); Starts (m,)/(n,) bzw. (B, m)/(B, n). Gibt immer Stapelform zurück."""
    A = np.asarray(A, float)
    if A.ndim == 2:
        A, x0, y0 = A[None], np.asarray(x0, float)[None], np.asarray(y0, float)[None]
    else:
        x0, y0 = np.asarray(x0, float), np.asarray(y0, float)
    if rounds < 1:
        raise ValueError("Mindestens eine Runde.")
    if method in STEP_METHODS:
        if eta is None or np.any(np.asarray(eta) <= 0):
            raise ValueError("Dieses Verfahren braucht eine positive Schrittweite.")
    if method == HEDGE:
        return hedge(A, x0, y0, eta, rounds, False, path_rounds, avg_rounds)
    if method == OPT:
        return hedge(A, x0, y0, eta, rounds, True, path_rounds, avg_rounds)
    if method == OGDA:
        return ogda(A, x0, y0, eta, rounds, path_rounds, avg_rounds)
    if method == EG:
        return extragradient(A, x0, y0, eta, rounds, path_rounds, avg_rounds)
    if method in RM_METHODS:
        return regret_matching_plus(A, x0, y0, rounds, predictive=method in (PRM, PRM_ALT), alternating=method in (RM_ALT, PRM_ALT), path_rounds=path_rounds, avg_rounds=avg_rounds)
    raise ValueError(f"Unbekanntes Verfahren: {method}")


def has_saddle_point(A):
    """Reines Gleichgewicht: ein Eintrag, der in seiner Spalte das Minimum (beste Antwort der Zeile) und in seiner Zeile das Maximum (beste Antwort der Spalte) ist."""
    A = np.asarray(A, float)
    return bool(np.any((A == A.min(axis=0, keepdims=True)) & (A == A.max(axis=1, keepdims=True))))


def stays_below_from(gap, tol):
    """Erste Runde (ab 1), ab der die Lücke bis zum Ende unter tol bleibt; None, wenn die letzte Runde nicht darunter liegt. gap: (T,)."""
    above = np.nonzero(np.asarray(gap) >= tol)[0]
    if above.size == 0:
        return 1
    first = int(above[-1]) + 2
    return first if first <= len(gap) else None
