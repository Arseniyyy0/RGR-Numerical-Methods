"""ЛР №4. Задача Коші. Варіант 17 (A = 0,4; права частина №0; y0 = 1,05; h = 0,1; [0; 1]).
y' = (A x + 0.3 y)(1 - x y) / (-x - 0.2 y).
Методи Ейлера та Рунге — Кутта 4-го порядку реалізовано вручну;
SciPy (DOP853) використано лише як чисельний еталон.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

A_CONST, X0, Y0, H, XEND = 0.4, 0.0, 1.05, 0.1, 1.0


def F(x, y):
    return (A_CONST * x + 0.3 * y) * (1 - x * y) / (-x - 0.2 * y)


def euler(h, n, keep_steps=False):
    xs = X0 + h * np.arange(n + 1)
    ys = np.zeros(n + 1)
    ys[0] = Y0
    steps = []
    for i in range(n):
        k = F(xs[i], ys[i])
        ys[i + 1] = ys[i] + h * k
        if keep_steps:
            steps.append((xs[i], ys[i], k, ys[i + 1]))
    return xs, ys, steps


def rk4(h, n, keep_steps=False):
    xs = X0 + h * np.arange(n + 1)
    ys = np.zeros(n + 1)
    ys[0] = Y0
    steps = []
    for i in range(n):
        x, y = xs[i], ys[i]
        k1 = F(x, y)
        k2 = F(x + h / 2, y + h * k1 / 2)
        k3 = F(x + h / 2, y + h * k2 / 2)
        k4 = F(x + h, y + h * k3)
        ys[i + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if keep_steps:
            steps.append((x, y, k1, k2, k3, k4, ys[i + 1]))
    return xs, ys, steps


def reference(xs):
    sol = solve_ivp(F, (X0, XEND), [Y0], method="DOP853", t_eval=xs, rtol=1e-13, atol=1e-14,
                    max_step=0.01)
    return sol.y[0]


def main():
    n = int(round((XEND - X0) / H))
    xs, ye, steps_e = euler(H, n, True)
    _, yr, steps_r = rk4(H, n, True)
    yref = reference(xs)

    # Рунге: розрахунок з кроком h/2, порівняння у спільних вузлах
    _, ye2, _ = euler(H / 2, 2 * n)
    _, yr2, _ = rk4(H / 2, 2 * n)
    run_e = np.abs(ye2[::2] - ye) / (2 ** 1 - 1)
    run_r = np.abs(yr2[::2] - yr) / (2 ** 4 - 1)

    err_e = np.abs(ye - yref)
    err_r = np.abs(yr - yref)

    # збіжність
    conv = []
    prev_e = prev_r = None
    for m in (1, 2, 4, 8):
        nn = n * m
        hh = H / m
        x_, e_, _ = euler(hh, nn)
        _, r_, _ = rk4(hh, nn)
        ref_ = reference(x_)
        Ee, Er = float(np.max(np.abs(e_ - ref_))), float(np.max(np.abs(r_ - ref_)))
        conv.append((hh, nn, Ee, Er,
                     (np.log2(prev_e / Ee) if prev_e else None),
                     (np.log2(prev_r / Er) if prev_r else None)))
        prev_e, prev_r = Ee, Er

    # знаменник та знак розв'язку (перевірка коректності задачі)
    xx = np.linspace(X0, XEND, 2001)
    yy = reference(xx)
    den_min = float(np.min(np.abs(-xx - 0.2 * yy)))

    log = {"A": A_CONST, "x0": X0, "y0": Y0, "h": H, "n": n, "xs": xs.tolist(),
           "euler": ye.tolist(), "rk4": yr.tolist(), "ref": yref.tolist(),
           "err_euler": err_e.tolist(), "err_rk4": err_r.tolist(),
           "runge_euler": run_e.tolist(), "runge_rk4": run_r.tolist(),
           "steps_euler": [list(map(float, s)) for s in steps_e[:2]],
           "steps_rk4": [list(map(float, s)) for s in steps_r[:2]],
           "conv": conv, "den_min": den_min, "y_min": float(yy.min()),
           "euler_h2": ye2[::2].tolist(), "rk4_h2": yr2[::2].tolist()}
    (OUT / "results.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5))
    xd = np.linspace(X0, XEND, 400)
    ax.plot(xd, reference(xd), "k-", lw=1.5, label="чисельний еталон (DOP853)")
    ax.plot(xs, ye, "bs--", ms=5, lw=1, label="метод Ейлера")
    ax.plot(xs, yr, "ro-", ms=5, lw=1, label="метод Рунге — Кутта 4")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "solutions.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(xs[1:], err_e[1:], "bs-", label="Ейлер")
    ax.semilogy(xs[1:], err_r[1:], "ro-", label="Рунге — Кутта 4")
    ax.set_xlabel("x"); ax.set_ylabel("|y_i − y_еталон|"); ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "errors.png", dpi=200); plt.close(fig)

    print("ЛР4: n=%d" % n)
    for i in range(n + 1):
        print("%.1f  %.10f  %.10f  %.10f" % (xs[i], ye[i], yr[i], yref[i]))
    print("max E Ейлер=%.3e, РК4=%.3e; |den|min=%.3f; y_min=%.4f" % (err_e.max(), err_r.max(), den_min, yy.min()))
    for c in conv:
        print(c)
    ok = (err_r.max() < err_e.max() and den_min > 1e-3 and conv[-1][4] > 0.9 and conv[-1][5] > 3.5)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
