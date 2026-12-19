"""ЛР №3. Чисельне інтегрування. Варіант 17.
I = ∫_{1}^{1.3} cos(3x + 1/x) dx, eps = 1e-5.
Трапецій — n із оцінки похибки; Сімпсон — принцип Рунге. Формули реалізовано вручну;
mpmath використано лише для еталонного значення інтеграла.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import sympy as sp

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

A, B, EPS = 1.0, 1.3, 1e-5


def g(x):
    x = np.asarray(x, dtype=float)
    return np.cos(3 * x + 1 / x)


def trapezoid(n):
    h = (B - A) / n
    x = A + h * np.arange(n + 1)
    y = g(x)
    return h * ((y[0] + y[-1]) / 2 + y[1:-1].sum())


def simpson(n):
    assert n % 2 == 0
    h = (B - A) / n
    x = A + h * np.arange(n + 1)
    y = g(x)
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def main():
    # --- еталон
    mp.mp.dps = 40
    I_ref = mp.quad(lambda t: mp.cos(3 * t + 1 / t), [1, mp.mpf("1.3")])
    I = float(I_ref)

    # --- похідні та їх максимуми
    t = sp.symbols("t")
    gs = sp.cos(3 * t + 1 / t)
    d2 = sp.lambdify(t, sp.diff(gs, t, 2), "numpy")
    d4 = sp.lambdify(t, sp.diff(gs, t, 4), "numpy")
    grid = np.linspace(A, B, 300001)
    M2 = float(np.max(np.abs(d2(grid))))
    M4 = float(np.max(np.abs(d4(grid))))
    x_M2 = float(grid[np.argmax(np.abs(d2(grid)))])
    x_M4 = float(grid[np.argmax(np.abs(d4(grid)))])

    # --- трапеції: n з оцінки похибки
    n_trap_real = math.sqrt(M2 * (B - A) ** 3 / (12 * EPS))
    n_trap = math.ceil(n_trap_real)
    T = trapezoid(n_trap)
    T_bound = M2 * (B - A) ** 3 / (12 * n_trap ** 2)
    T_prev_bound = M2 * (B - A) ** 3 / (12 * (n_trap - 1) ** 2)
    trap_nodes = (A + (B - A) / n_trap * np.arange(n_trap + 1))

    # --- Сімпсон + Рунге
    rows = []
    n = 2
    S_prev = simpson(n)
    rows.append((n, (B - A) / n, S_prev, None, abs(I - S_prev)))
    n_final = None
    while True:
        n *= 2
        S = simpson(n)
        R = abs(S - S_prev) / 15
        rows.append((n, (B - A) / n, S, R, abs(I - S)))
        if R < EPS:
            n_final, S_final, R_final = n, S, R
            break
        S_prev = S
    S_bound = M4 * (B - A) ** 5 / (180 * n_final ** 4)

    # Додаткове порівняння: теоретична кількість інтервалів Сімпсона
    n_simp_theory = math.ceil((M4 * (B - A) ** 5 / (180 * EPS)) ** 0.25)
    n_simp_theory += n_simp_theory % 2

    # деталі першого кроку Сімпсона n=4 (для покрокового розрахунку)
    n_demo = rows[1][0]
    hd = (B - A) / n_demo
    xd = A + hd * np.arange(n_demo + 1)
    yd = g(xd)

    # деталі трапецій (перші вузли)
    ht = (B - A) / n_trap

    log = {
        "A": A, "B": B, "EPS": EPS, "I_ref": str(mp.nstr(I_ref, 25)), "I": I,
        "M2": M2, "x_M2": x_M2, "M4": M4, "x_M4": x_M4,
        "n_trap_real": n_trap_real, "n_trap": n_trap, "ht": ht, "T": T,
        "T_err": abs(I - T), "T_bound": T_bound, "T_prev_bound": T_prev_bound,
        "trap_nodes": trap_nodes.tolist(), "trap_y": g(trap_nodes).tolist(),
        "simpson_rows": rows, "n_final": n_final, "S_final": S_final, "R_final": R_final,
        "S_err": abs(I - S_final), "S_bound": S_bound, "n_simp_theory": n_simp_theory,
        "demo": {"n": n_demo, "h": hd, "x": xd.tolist(), "y": yd.tolist()},
        "T_vs_n": [(m, trapezoid(m), abs(I - trapezoid(m))) for m in (4, 8, 16, 32, n_trap)],
    }
    (OUT / "results.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")

    # --- графіки
    xx = np.linspace(A, B, 600)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(xx, g(xx), "k-", lw=2, label="f(x) = cos(3x + 1/x)")
    nt = 8   # для наочності показано укрупнену сітку
    xt = A + (B - A) / nt * np.arange(nt + 1)
    ax.fill_between(xt, g(xt), alpha=0.25, color="tab:blue", step=None, label="трапеції (n = 8, для наочності)")
    for xi in xt:
        ax.plot([xi, xi], [0, g(xi)], color="tab:blue", lw=0.8)
    ax.plot(xt, g(xt), "bo-", ms=4, lw=1)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "trapezoid.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(xx, g(xx), "k-", lw=2, label="f(x) = cos(3x + 1/x)")
    ns = 4
    hs = (B - A) / ns
    xs = A + hs * np.arange(ns + 1)
    for k in range(0, ns, 2):
        x0, x1, x2 = xs[k], xs[k + 1], xs[k + 2]
        pts = np.array([x0, x1, x2]); vals = g(pts)
        co = np.polyfit(pts, vals, 2)
        xp = np.linspace(x0, x2, 100)
        ax.plot(xp, np.polyval(co, xp), "r--", lw=1.6, label="параболи Сімпсона (n = 4)" if k == 0 else None)
        ax.fill_between(xp, np.polyval(co, xp), alpha=0.18, color="tab:red")
    ax.plot(xs, g(xs), "ro", ms=5)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "simpson.png", dpi=200); plt.close(fig)

    print("ЛР3: I_ref = %s" % mp.nstr(I_ref, 20))
    print("M2=%.6f (x=%.3f)  M4=%.6f (x=%.3f)" % (M2, x_M2, M4, x_M4))
    print("Трапеції: n>=%.4f -> n=%d, T=%.10f, |I-T|=%.3e, межа=%.3e (n-1: %.3e)"
          % (n_trap_real, n_trap, T, abs(I - T), T_bound, T_prev_bound))
    for r_ in rows:
        print("Сімпсон n=%d h=%.4f S=%.10f R=%s |I-S|=%.3e" % (r_[0], r_[1], r_[2],
              ("%.3e" % r_[3]) if r_[3] is not None else "—", r_[4]))
    print("Сімпсон: n=%d, S=%.10f, межа=%.3e, n за теор. оцінкою=%d" % (n_final, S_final, S_bound, n_simp_theory))
    ok = (abs(I - T) < EPS and abs(I - S_final) < EPS and R_final < EPS and T_bound < EPS
          and abs(I - T) <= T_bound and abs(I - S_final) <= S_bound)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
