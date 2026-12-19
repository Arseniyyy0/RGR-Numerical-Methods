"""ЛР №2. Кубічний інтерполяційний сплайн. Варіант 17.
f(x) = cos^4(x - 6); 11 вузлів на [5; 6]; граничні умови 2-го роду S''(a)=f''(a), S''(b)=f''(b).
Сплайн будується методом моментів + прогонка (реалізовано вручну).
SciPy використано лише як незалежний еталон для перевірки.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

A, B, N = 5.0, 6.0, 10

f = lambda x: np.cos(np.asarray(x, dtype=float) - 6.0) ** 4
f2 = lambda x: 12 * np.cos(x - 6) ** 2 * np.sin(x - 6) ** 2 - 4 * np.cos(x - 6) ** 4   # f''
# f'(x) = -4 cos^3(x-6) sin(x-6);   f''(x) = 12 cos^2 sin^2 - 4 cos^4


def thomas(l, d, u, r):
    """Метод прогонки для тридіагональної системи l_i x_{i-1} + d_i x_i + u_i x_{i+1} = r_i.
    Повертає розв'язок, коефіцієнти P, Q."""
    n = len(d)
    P = np.zeros(n)
    Q = np.zeros(n)
    P[0] = -u[0] / d[0]
    Q[0] = r[0] / d[0]
    for i in range(1, n):
        den = d[i] + l[i] * P[i - 1]
        P[i] = -u[i] / den
        Q[i] = (r[i] - l[i] * Q[i - 1]) / den
    x = np.zeros(n)
    x[-1] = Q[-1]
    for i in range(n - 2, -1, -1):
        x[i] = P[i] * x[i + 1] + Q[i]
    return x, P, Q


def build_spline(a, b, n, ya, yb_dummy=None):
    """Повертає вузли, значення, моменти та коефіцієнти кубічних частин."""
    x = np.linspace(a, b, n + 1)
    h = (b - a) / n
    y = f(x)
    M0, Mn = float(f2(a)), float(f2(b))
    m = n - 1
    r = 6.0 * (y[2:] - 2 * y[1:-1] + y[:-2]) / h ** 2
    r[0] -= M0
    r[-1] -= Mn
    l = np.ones(m); l[0] = 0.0
    u = np.ones(m); u[-1] = 0.0
    d = 4.0 * np.ones(m)
    Min, P, Q = thomas(l, d, u, r)
    M = np.concatenate(([M0], Min, [Mn]))
    # коефіцієнти S_i(x) = a_i + b_i t + c_i t^2 + d_i t^3, t = x - x_{i-1}
    ai = y[:-1]
    ci = M[:-1] / 2
    di = (M[1:] - M[:-1]) / (6 * h)
    bi = (y[1:] - y[:-1]) / h - h * (2 * M[:-1] + M[1:]) / 6
    return dict(x=x, y=y, h=h, M=M, r=r, P=P, Q=Q, a=ai, b=bi, c=ci, d=di, M0=M0, Mn=Mn)


def evaluate(sp_, xs):
    xs = np.asarray(xs, dtype=float)
    idx = np.clip(np.searchsorted(sp_["x"], xs, side="right") - 1, 0, len(sp_["a"]) - 1)
    t = xs - sp_["x"][idx]
    return sp_["a"][idx] + sp_["b"][idx] * t + sp_["c"][idx] * t ** 2 + sp_["d"][idx] * t ** 3


def grid_error(n):
    s = build_spline(A, B, n, None)
    g = np.linspace(A, B, 20001)
    return float(np.max(np.abs(f(g) - evaluate(s, g))))


def main():
    s = build_spline(A, B, N, None)
    h = s["h"]
    x, y, M = s["x"], s["y"], s["M"]

    # --- M4 = max|f''''| на [a;b] (символьно)
    t = sp.symbols("t")
    f4 = sp.lambdify(t, sp.diff(sp.cos(t - 6) ** 4, t, 4), "numpy")
    M4 = float(np.max(np.abs(f4(np.linspace(A, B, 200001)))))
    bound = 7.0 / 64.0 * h ** 4 * M4

    # --- перевірки умов сплайна
    xi = x[1:-1]
    idx = np.arange(1, N)
    tL = h
    S_left = s["a"][idx - 1] + s["b"][idx - 1] * tL + s["c"][idx - 1] * tL ** 2 + s["d"][idx - 1] * tL ** 3
    S_right = s["a"][idx]
    S1_left = s["b"][idx - 1] + 2 * s["c"][idx - 1] * tL + 3 * s["d"][idx - 1] * tL ** 2
    S1_right = s["b"][idx]
    S2_left = 2 * s["c"][idx - 1] + 6 * s["d"][idx - 1] * tL
    S2_right = 2 * s["c"][idx]
    last_val = s["a"][-1] + s["b"][-1] * h + s["c"][-1] * h ** 2 + s["d"][-1] * h ** 3
    checks = {
        "interp_nodes": float(max(np.max(np.abs(S_left - y[1:-1])), abs(last_val - y[-1]))),
        "cont_S1": float(np.max(np.abs(S1_left - S1_right))),
        "cont_S2": float(np.max(np.abs(S2_left - S2_right))),
        "bc_left": abs(2 * s["c"][0] - s["M0"]),
        "bc_right": abs(2 * s["c"][-1] + 6 * s["d"][-1] * h - s["Mn"]),
    }
    # звірка зі SciPy (еталон)
    cs = CubicSpline(x, y, bc_type=((2, s["M0"]), (2, s["Mn"])))
    g = np.linspace(A, B, 5001)
    checks["scipy_diff"] = float(np.max(np.abs(cs(g) - evaluate(s, g))))
    # перевірка залишку системи моментів
    resid = M[:-2] + 4 * M[1:-1] + M[2:] - 6 * (y[2:] - 2 * y[1:-1] + y[:-2]) / h ** 2
    checks["moment_system"] = float(np.max(np.abs(resid)))

    # --- похибка
    fine = np.linspace(A, B, 10001)
    err = np.abs(f(fine) - evaluate(s, fine))
    mids = (x[:-1] + x[1:]) / 2
    mid_tab = [(float(m_), float(f(m_)), float(evaluate(s, m_)),
                abs(float(f(m_)) - float(evaluate(s, m_)))) for m_ in mids]
    conv = []
    prev = None
    for n_ in (10, 20, 40, 80):
        e = grid_error(n_)
        conv.append((n_ + 1, (B - A) / n_, e, (prev / e if prev else None)))
        prev = e

    log = {"A": A, "B": B, "N": N, "h": h,
           "nodes": x.tolist(), "y": y.tolist(), "M": M.tolist(), "r": s["r"].tolist(),
           "P": s["P"].tolist(), "Q": s["Q"].tolist(),
           "a": s["a"].tolist(), "b": s["b"].tolist(), "c": s["c"].tolist(), "d": s["d"].tolist(),
           "M0": s["M0"], "Mn": s["Mn"], "M4": M4, "bound": bound,
           "checks": checks, "max_err": float(err.max()), "x_max_err": float(fine[err.argmax()]),
           "mid_tab": mid_tab, "conv": conv}
    (OUT / "results.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")

    # --- графіки
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(fine, f(fine), "k-", lw=2, label="f(x) = cos⁴(x − 6)")
    ax.plot(fine, evaluate(s, fine), "r--", lw=1.6, label="сплайн S(x)")
    ax.plot(x, y, "go", ms=7, label="вузли сплайна")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "spline.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(fine, err, "b-")
    ax.plot(x, np.zeros_like(x), "go")
    ax.set_xlabel("x"); ax.set_ylabel("|f(x) − S(x)|"); ax.grid(alpha=0.3)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.tight_layout(); fig.savefig(OUT / "error.png", dpi=200); plt.close(fig)

    print("ЛР2: M0=%.9f Mn=%.9f; M4=%.6f; теор. межа=%.3e; сіткова max похибка=%.3e"
          % (s["M0"], s["Mn"], M4, bound, err.max()))
    print("перевірки:", checks)
    print("збіжність:", conv)
    ok = (max(v for k, v in checks.items()) < 1e-10 and err.max() <= bound)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
