"""
Numerical model of sea-lice quota trading between three salmon farming sites.

Project thesis, TIØ4550, NTNU (autumn 2026).

The model compares three regulatory designs under three exposure-weight scenarios:

  1. Individual compliance      - each site must stay within its own quotas, no trading.
  2. Emission quota trading     - one quota covers one emission unit at any site;
                                  total emissions are capped at Q = 24.
  3. Exposure allowance trading - one allowance covers one unit of weighted exposure;
                                  site i surrenders w_i allowances per emission unit;
                                  total weighted exposure is capped at R = 48.

Notation follows Chapter 4 of the thesis:
  baseline emissions per site   = 10
  abatement                     a_i, 0 <= a_i <= 10
  emissions                     e_i = 10 - a_i
  abatement cost                C_i(a_i) = 0.5 * c_i * a_i^2,  c = (1, 3, 2)
  exposure index                E = sum_i w_i * e_i

The trading problems are solved with SciPy's SLSQP method, and the solutions
are checked against the analytical optimality conditions:
  emission quota trading:     c_i a_i       equal across sites (= p_M)
  exposure allowance trading: c_i a_i / w_i equal across sites (= p_E)
"""

import numpy as np
from scipy.optimize import minimize

SITES = ["A", "B", "C"]
BASELINE = 10.0                       # baseline emissions per site
C = np.array([1.0, 3.0, 2.0])         # abatement cost coefficients c_i
Q_PER_SITE = 8.0                      # initial emission quotas per site
Q_TOTAL = 3 * Q_PER_SITE              # emission cap (24)

SCENARIOS = {
    "Equal exposure weights":               np.array([2.0, 2.0, 2.0]),
    "Cheap abatement at low-impact sites":  np.array([1.0, 3.0, 2.0]),
    "Cheap abatement at high-impact sites": np.array([3.0, 1.0, 2.0]),
}


def abatement_cost(a):
    """Total abatement cost, sum_i 0.5 * c_i * a_i^2."""
    return 0.5 * np.sum(C * a ** 2)


def solve_min_cost(constraint):
    """Minimise total abatement cost subject to one linear constraint and 0 <= a_i <= 10."""
    result = minimize(
        fun=abatement_cost,
        x0=np.full(3, 2.0),
        jac=lambda a: C * a,
        bounds=[(0.0, BASELINE)] * 3,
        constraints=[constraint],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def individual_compliance():
    """Each site holds 8 quotas and cannot trade, so each must abate 2 units."""
    return np.full(3, BASELINE - Q_PER_SITE)


def emission_quota_trading():
    """Total emissions must not exceed 24: sum_i (10 - a_i) <= 24."""
    constraint = {"type": "ineq", "fun": lambda a: Q_TOTAL - np.sum(BASELINE - a)}
    return solve_min_cost(constraint)


def exposure_allowance_trading(w):
    """Total weighted exposure must not exceed R = sum_i 8 w_i (= 48)."""
    R = np.sum(Q_PER_SITE * w)
    constraint = {"type": "ineq", "fun": lambda a: R - np.sum(w * (BASELINE - a))}
    return solve_min_cost(constraint)


def check_equal(values, tol=1e-6):
    """Check that the optimality condition holds (all values equal for interior solutions)."""
    return np.max(values) - np.min(values) < tol


def report(design, a, w, allowance_units=False):
    e = BASELINE - a
    exposure = w * e
    mc = C * a
    mc_per_exposure = mc / w
    if allowance_units:
        initial = Q_PER_SITE * w
        net = w * e - initial
    else:
        initial = np.full(3, Q_PER_SITE)
        net = e - initial

    print(f"  {design}")
    print(f"    {'Site':<5}{'Abate':>8}{'Emis':>8}{'Expo':>8}{'Cost':>8}"
          f"{'MC':>8}{'MC/w':>8}{'Init':>7}{'Net':>8}")
    for i, s in enumerate(SITES):
        print(f"    {s:<5}{a[i]:>8.3f}{e[i]:>8.3f}{exposure[i]:>8.3f}"
              f"{0.5 * C[i] * a[i] ** 2:>8.3f}{mc[i]:>8.3f}{mc_per_exposure[i]:>8.3f}"
              f"{initial[i]:>7.0f}{net[i]:>8.3f}")
    print(f"    {'Total':<5}{a.sum():>8.3f}{e.sum():>8.3f}{exposure.sum():>8.3f}"
          f"{abatement_cost(a):>8.3f}")
    return e.sum(), abatement_cost(a), exposure.sum()


def main():
    summary = []
    for name, w in SCENARIOS.items():
        print(f"\n=== Scenario: {name}, weights {tuple(int(x) for x in w)} ===")

        a_ic = individual_compliance()
        summary.append((name, "Individual", *report("Individual compliance", a_ic, w)))

        a_eq = emission_quota_trading()
        assert check_equal(C * a_eq), "Marginal costs not equalised"
        summary.append((name, "Emission trading", *report("Emission quota trading", a_eq, w)))

        a_ex = exposure_allowance_trading(w)
        assert check_equal(C * a_ex / w), "Marginal cost per exposure unit not equalised"
        summary.append((name, "Exposure trading",
                        *report("Exposure allowance trading", a_ex, w, allowance_units=True)))

    print("\n=== Summary (cf. Table 5.4.1 in the thesis) ===")
    print(f"{'Scenario':<38}{'Design':<18}{'Emissions':>10}{'Cost':>9}{'Exposure':>10}")
    for name, design, emis, cost, expo in summary:
        print(f"{name:<38}{design:<18}{emis:>10.3f}{cost:>9.3f}{expo:>10.3f}")


if __name__ == "__main__":
    main()
