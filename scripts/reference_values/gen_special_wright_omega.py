"""Reference values of the Wright omega function for scirs2-special/tests/wright_omega_reference.rs.

omega(z) = W_K(exp(z)), K = ceil((Im z - pi) / (2 pi)), computed with mpmath and 60 digits.

usage: uv run --no-project --with mpmath python gen_special_wright_omega.py
"""
from mpmath import mp, mpf, mpc, lambertw, exp, pi, ceil, log

mp.dps = 60


def omega(x, y):
    z = mpc(mpf(x), mpf(y))
    # exp(z) below the range of the branches needs the expansion W_0(t) = t
    w = lambertw(exp(z), int(ceil((z.imag - pi) / (2 * pi))))
    assert abs(w + log(w) - z) < mpf(10) ** -40 * (1 + abs(z)), (x, y)
    return w


REAL = [-700.5, -60.0, -50.5, -49.5, -20.25, -5.0, -2.5, -2.0, -1.25, -1.0, -0.75, -0.3, 0.0, 0.4, 0.5,
        1.0, 1.7, 2.0, 3.3, 7.0, 42.0, 1e3, 1e10, 3e20, 1e300]
COMPLEX = [(0.5, 3.0), (-1.0, 2.0), (2.0, -1.0), (-0.5, -0.5), (0.0, 1.0), (0.3, 0.2), (1.5, 1.5), (-1.0, 3.0),
           (-1.0, 3.141592653589793), (-1.0, 3.1415926), (-0.999, 3.1416), (-1.001, 3.1416), (-1.001, 3.14159),
           (-1.3, 3.5), (-1.3, 2.9), (-0.7, 3.5), (-3.0, 3.1), (-3.0, 3.1415), (-3.0, 3.1416), (-3.0, 3.2),
           (-40.0, 1.0), (-40.0, 3.14), (-40.0, 3.15), (-40.0, 20.0), (-2.0, 2.0), (-2.0, 5.0), (-8.0, -4.0),
           (0.0, 6.0), (0.0, -9.5), (3.0, 3.0), (5.0, -3.2), (12.0, 40.0), (-15.0, -40.0), (100.0, 0.5),
           (-1e6, 3.0), (-1e6, 4.0), (1e8, -1e8), (0.0, 1e12), (1e-9, 1e-9), (1.0, 1e-7)]
if __name__ == "__main__":
    print("const REAL: [(f64, f64); %d] = [" % len(REAL))
    for x in REAL:
        print(f"    ({x!r}, {float(omega(x, 0).real)!r}),")
    print("];\nconst COMPLEX: [(f64, f64, f64, f64); %d] = [" % len(COMPLEX))
    for x, y in COMPLEX:
        w = omega(x, y)
        print(f"    ({x!r}, {y!r}, {float(w.real)!r}, {float(w.imag)!r}),")
    print("];")
