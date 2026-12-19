"""ЛР №1. Інтерполяція: многочлени Лагранжа та Ньютона. Варіант 17.
f(x) = lg(x^2 + 1), eps = 1e-3.
Інтерполяційні многочлени реалізовано вручну (без готових функцій інтерполяції).
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

A, B, N = 1.0, 2.0, 5          # 6 вузлів x0..x5
EPS = 1e-3
H = (B - A) / N
X1, X2 = 1.5, 0.9              # x1 всередині [a;b], не вузол; x2 < a


def f(x):
    return np.log10(np.asarray(x, dtype=float) ** 2 + 1.0)


def lagrange(nodes, ys, x):
    """L_n(x) = sum y_i * prod_{j!=i} (x - x_j)/(x_i - x_j)."""
    x = np.asarray(x, dtype=float)
    total = np.zeros_like(x)
    terms = []
    for i, xi in enumerate(nodes):
        li = np.ones_like(x)
        for j, xj in enumerate(nodes):
            if j != i:
                li = li * (x - xj) / (xi - xj)
        terms.append(ys[i] * li)
        total = total + ys[i] * li
    return total, terms


def diff_table(ys):
    """Скінченні різниці Δ^k y_i."""
    table = [list(ys)]
    for k in range(1, len(ys)):
        prev = table[-1]
        table.append([prev[i + 1] - prev[i] for i in range(len(prev) - 1)])
    return table


def newton(nodes, ys, x):
    """Перша інтерполяційна формула Ньютона для рівновіддалених вузлів."""
    x = np.asarray(x, dtype=float)
    h = nodes[1] - nodes[0]
    q = (x - nodes[0]) / h
    tab = diff_table(ys)
    total = np.full_like(x, tab[0][0])
    terms = [np.full_like(x, tab[0][0])]
    coef = np.ones_like(x)
    for k in range(1, len(ys)):
        coef = coef * (q - (k - 1)) / k
        term = tab[k][0] * coef
        terms.append(term)
        total = total + term
    return total, terms


def main():
    nodes = A + H * np.arange(N + 1)
    ys = f(nodes)
    tab = diff_table(list(ys))

    # --- значення в контрольних точках
    res = {}
    for name, p in (("x1", X1), ("x2", X2)):
        Lv, Lt = lagrange(nodes, ys, np.array([p]))
        Nv, Nt = newton(nodes, ys, np.array([p]))
        fx = float(f(p))
        res[name] = {
            "x": p, "q": (p - A) / H, "f": fx, "L": float(Lv[0]), "N": float(Nv[0]),
            "eL": abs(fx - float(Lv[0])), "eN": abs(fx - float(Nv[0])),
            "L_terms": [float(t[0]) for t in Lt], "N_terms": [float(t[0]) for t in Nt],
        }

    # --- залишковий член: M6 = max |f^(6)| на [min(x2,a); b]
    xs = sp.symbols("x")
    fs = sp.log(xs ** 2 + 1) / sp.log(10)
    d6 = sp.lambdify(xs, sp.diff(fs, xs, 6), "numpy")
    d6_expr = str(sp.simplify(sp.diff(fs, xs, 6)))
    for name, p in (("x1", X1), ("x2", X2)):
        lo, hi = min(A, p), max(B, p)
        grid = np.linspace(lo, hi, 200001)
        M6 = float(np.max(np.abs(d6(grid))))
        omega = float(np.prod(np.abs(p - nodes)))
        res[name]["M6"] = M6
        res[name]["omega"] = omega
        res[name]["bound"] = M6 / math.factorial(N + 1) * omega
    grid = np.linspace(A, B, 200001)
    M6_ab = float(np.max(np.abs(d6(grid))))
    om_max = float(np.max(np.abs(np.prod([grid - xi for xi in nodes], axis=0))))
    bound_whole = M6_ab / 720 * om_max

    # --- розкладання в степеневий вигляд за q (для аналітичного запису)
    q = sp.symbols("q")
    Nq = tab[0][0]
    prod = 1
    for k in range(1, N + 1):
        prod = prod * (q - (k - 1))
        Nq += sp.Float(tab[k][0]) * prod / sp.factorial(k)
    poly_q = sp.Poly(sp.expand(Nq), q)
    q_coefs = [float(c) for c in poly_q.all_coeffs()[::-1]]   # від q^0 до q^5

    # --- тестування
    dense = np.linspace(A, B, 1001)
    dense_ext = np.linspace(X2, B, 1201)
    Ld, _ = lagrange(nodes, ys, dense_ext)
    Nd, _ = newton(nodes, ys, dense_ext)
    nodes_resid = float(np.max(np.abs(lagrange(nodes, ys, nodes)[0] - ys)))
    LN_diff = float(np.max(np.abs(Ld - Nd)))
    err_dense = float(np.max(np.abs(f(dense) - lagrange(nodes, ys, dense)[0])))
    err_ext = float(np.max(np.abs(f(dense_ext) - Ld)))
    # тест: точне відтворення многочлена 5-го степеня
    pt = lambda t: 2 * t ** 5 - t ** 3 + 0.5 * t - 4
    tl = float(np.max(np.abs(lagrange(nodes, pt(nodes), dense)[0] - pt(dense))))
    tn = float(np.max(np.abs(newton(nodes, pt(nodes), dense)[0] - pt(dense))))

    log = {
        "A": A, "B": B, "N": N, "H": H, "EPS": EPS, "X1": X1, "X2": X2,
        "nodes": nodes.tolist(), "ys": ys.tolist(),
        "diff_table": [[float(v) for v in row] for row in tab],
        "points": res, "q_coefs": q_coefs, "d6_expr": d6_expr,
        "M6_ab": M6_ab, "omega_max": om_max, "bound_whole": bound_whole,
        "tests": {"nodes_resid": nodes_resid, "L_minus_N": LN_diff,
                  "max_err_ab": err_dense, "max_err_ext": err_ext,
                  "poly5_L": tl, "poly5_N": tn},
    }
    (OUT / "results.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")

    # --- графіки
    xx = np.linspace(0.6, 2.2, 800)
    Lx, _ = lagrange(nodes, ys, xx)
    Nx, _ = newton(nodes, ys, xx)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xx, f(xx), "k-", lw=2, label="f(x) = lg(x²+1)")
    ax.plot(xx, Lx, "r--", lw=1.6, label="L₅(x)")
    ax.plot(xx, Nx, "b:", lw=2.2, label="N₅(x)")
    ax.plot(nodes, ys, "go", ms=7, label="вузли інтерполяції")
    for name, p in (("x¹", X1), ("x²", X2)):
        ax.plot([p], [float(f(p))], "m*", ms=13)
        ax.annotate(name, (p, float(f(p))), textcoords="offset points", xytext=(5, -14))
    ax.axvline(A, color="gray", lw=0.7, ls=":")
    ax.axvline(B, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "interpolation.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(xx, np.maximum(np.abs(f(xx) - Lx), 1e-17), "r-", label="|f − L₅|")
    ax.semilogy(xx, np.maximum(np.abs(f(xx) - Nx), 1e-17), "b--", label="|f − N₅|")
    ax.axhline(EPS, color="k", ls=":", label="ε = 10⁻³")
    ax.plot(nodes, np.full_like(nodes, 1e-17), "go")
    ax.set_xlabel("x"); ax.set_ylabel("абсолютна похибка"); ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "error.png", dpi=200); plt.close(fig)

    print("ЛР1: вузли", nodes, "\nf(x1)=%.10f L=%.10f N=%.10f eL=%.3e bound=%.3e"
          % (res["x1"]["f"], res["x1"]["L"], res["x1"]["N"], res["x1"]["eL"], res["x1"]["bound"]))
    print("f(x2)=%.10f L=%.10f N=%.10f eL=%.3e bound=%.3e"
          % (res["x2"]["f"], res["x2"]["L"], res["x2"]["N"], res["x2"]["eL"], res["x2"]["bound"]))
    print("bound на [a;b]: %.3e; тести:" % bound_whole, log["tests"])
    ok = (nodes_resid < 1e-12 and LN_diff < 1e-10 and tl < 1e-9 and tn < 1e-9
          and res["x1"]["eL"] <= res["x1"]["bound"] and res["x2"]["eL"] <= res["x2"]["bound"]
          and res["x1"]["bound"] < EPS and res["x2"]["bound"] < EPS)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
