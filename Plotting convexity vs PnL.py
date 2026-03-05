import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt
from butterflytrade_core import solve_cash_and_dv01_neutral, compute_parallel_pnl_series

# Example 1 setup
bonds = [
    {"name": "2Y",  "maturity_years": 2,  "coupon_rate": 0.05, "face": 100.0},
    {"name": "5Y",  "maturity_years": 5,  "coupon_rate": 0.05, "face": 100.0},
    {"name": "10Y", "maturity_years": 10, "coupon_rate": 0.05, "face": 100.0},
]
y0 = 0.05
q = solve_cash_and_dv01_neutral(bonds, y0, body_name="5Y", body_qty=-1000.0)

shifts_bp = np.arange(-200, 201, 5)
pnl_exact, pnl_quad = compute_parallel_pnl_series(bonds, y0, q, shifts_bp)


plt.figure()
plt.plot(shifts_bp, pnl_exact, label="Exact repricing P&L")
plt.plot(shifts_bp, pnl_quad,  label=r"Quadratic approx: $0.5\,\mathrm{Conv}\,(\Delta y)^2$")
plt.axhline(0.0)
plt.axvline(0.0)
plt.title("Cash- & DV01-neutral Butterfly — Exact P&L vs 0.5·Conv·(Δy)^2")
plt.xlabel("Parallel shift (bp)")
plt.ylabel("P&L ($)")
plt.legend()
plt.show()