import numpy as np

import matplotlib.pyplot as plt

def price_coupon_bond_annual(y: float, T: int, c: float, F: float = 100.0) -> float:
    """
    Annual-pay bond price with annual-compounded YTM.

    Parameters
    ----------
    y : float
        Yield (decimal).
    T : int
        Maturity in years.
    c : float
        Coupon rate (decimal).
    F : float
        Face value.

    Returns
    -------
    float
        Dirty price.
    """
    C = c * F
    d = 1.0 + y
    return sum(C / (d ** t) for t in range(1, T + 1)) + F / (d ** T)


def d2P_dy2_numeric(bond: dict, y: float, h: float = 1e-4) -> float:
    """
    Second derivative d^2P/dy^2 via central difference.

    Parameters
    ----------
    bond : dict
        Keys: maturity_years, coupon_rate, face.
    y : float
        Yield (decimal).
    h : float
        Step size in yield units.

    Returns
    -------
    float
        Approximation of d^2P/dy^2.
    """
    p_up = price_coupon_bond_annual(y + h, bond["maturity_years"], bond["coupon_rate"], bond["face"])
    p_0  = price_coupon_bond_annual(y,     bond["maturity_years"], bond["coupon_rate"], bond["face"])
    p_dn = price_coupon_bond_annual(y - h, bond["maturity_years"], bond["coupon_rate"], bond["face"])
    return (p_up - 2.0 * p_0 + p_dn) / (h ** 2)


def dP_dy_numeric(bond: dict, y: float, h: float = 1e-5) -> float:
    """
    First derivative dP/dy via central difference.

    Parameters
    ----------
    bond : dict
        Keys: maturity_years, coupon_rate, face.
    y : float
        Yield (decimal).
    h : float
        Step size in yield units.

    Returns
    -------
    float
        Approximation of dP/dy.
    """
    p_up = price_coupon_bond_annual(y + h, bond["maturity_years"], bond["coupon_rate"], bond["face"])
    p_dn = price_coupon_bond_annual(y - h, bond["maturity_years"], bond["coupon_rate"], bond["face"])
    return (p_up - p_dn) / (2.0 * h)


def solve_cash_and_dv01_neutral(bonds: list, y0: float, body_name: str, body_qty: float) -> dict:
    """
    Solve wing quantities so portfolio is cash-neutral and DV01-neutral (parallel) at y0.

    Parameters
    ----------
    bonds : list
        Three bond dicts with keys: name, maturity_years, coupon_rate, face.
    y0 : float
        Base yield (decimal).
    body_name : str
        Name of body bond.
    body_qty : float
        Fixed body quantity (e.g., -1000).

    Returns
    -------
    dict
        Quantities mapping {name: qty}.
    """
    bmap = {b["name"]: b for b in bonds}
    wings = [b["name"] for b in bonds if b["name"] != body_name]
    w1, w2 = bmap[wings[0]], bmap[wings[1]]
    body = bmap[body_name]

    P_body = price_coupon_bond_annual(y0, body["maturity_years"], body["coupon_rate"], body["face"])
    P_w1   = price_coupon_bond_annual(y0, w1["maturity_years"],   w1["coupon_rate"],   w1["face"])
    P_w2   = price_coupon_bond_annual(y0, w2["maturity_years"],   w2["coupon_rate"],   w2["face"])

    dP_body = dP_dy_numeric(body, y0)
    dP_w1   = dP_dy_numeric(w1,   y0)
    dP_w2   = dP_dy_numeric(w2,   y0)

    A = np.array([[P_w1,   P_w2],
                  [dP_w1,  dP_w2]], dtype=float)
    rhs = -body_qty * np.array([P_body, dP_body], dtype=float)

    q1, q2 = np.linalg.solve(A, rhs)
    return {wings[0]: float(q1), wings[1]: float(q2), body_name: float(body_qty)}


def portfolio_value(bonds: list, y: float, q: dict) -> float:
    """
    Portfolio MTM at yield y.

    Parameters
    ----------
    bonds : list
        Bond dicts.
    y : float
        Yield (decimal).
    q : dict
        Quantities mapping.

    Returns
    -------
    float
        Portfolio value.
    """
    return sum(
        q.get(b["name"], 0.0) * price_coupon_bond_annual(y, b["maturity_years"], b["coupon_rate"], b["face"])
        for b in bonds
    )


def portfolio_convexity(bonds: list, y0: float, q: dict, h: float = 1e-4) -> float:
    """
    Portfolio second derivative d^2V/dy^2 at y0 (the "dollar convexity" in this setup).

    Parameters
    ----------
    bonds : list
        Bond dicts.
    y0 : float
        Base yield.
    q : dict
        Quantities.
    h : float
        Step size for second derivative.

    Returns
    -------
    float
        Approximation of d^2V/dy^2.
    """
    return sum(q.get(b["name"], 0.0) * d2P_dy2_numeric(b, y0, h=h) for b in bonds)


# ---- Example 1 (annual coupon bonds, parallel-shift-only world) ----
bonds = [
    {"name": "2Y",  "maturity_years": 2,  "coupon_rate": 0.05, "face": 100.0},
    {"name": "5Y",  "maturity_years": 5,  "coupon_rate": 0.05, "face": 100.0},
    {"name": "10Y", "maturity_years": 10, "coupon_rate": 0.05, "face": 100.0},
]
y0 = 0.05
q = solve_cash_and_dv01_neutral(bonds, y0, body_name="5Y", body_qty=-1000.0)

# Exact P&L by repricing
shifts_bp = np.arange(-200, 201, 5)
V0 = portfolio_value(bonds, y0, q)
pnl_exact = np.array([portfolio_value(bonds, y0 + s/10000.0, q) - V0 for s in shifts_bp], dtype=float)

# Convexity approximation: 0.5 * (d^2V/dy^2) * (Δy)^2
Conv = portfolio_convexity(bonds, y0, q, h=1e-4)
dy = shifts_bp / 10000.0
pnl_quad = 0.5 * Conv * (dy ** 2)

# Plot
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