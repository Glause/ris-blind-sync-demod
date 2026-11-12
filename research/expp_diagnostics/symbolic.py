"""Reproduce the archived exact real-W/complex-data algebra; no receiver changes."""
import argparse
import json
import sympy as sp
from .runner import OUT


def checks():
    variables = sp.symbols('w00 w01 w10 w11', real=True)
    w = sp.Matrix(2, 2, variables)
    yr = sp.symbols('yr0:2', real=True)
    yi = sp.symbols('yi0:2', real=True)
    tr = sp.symbols('tr0:2', real=True)
    ti = sp.symbols('ti0:2', real=True)
    y = sp.Matrix([yr[i] + sp.I*yi[i] for i in range(2)])
    t = sp.Matrix([tr[i] + sp.I*ti[i] for i in range(2)])
    c = (y.conjugate().T*w*t)[0]
    objective = -sp.expand(c*sp.conjugate(c))
    formula = -2*sp.re(sp.conjugate(c)*y.conjugate()*t.T)
    errors = [str(sp.simplify(sp.diff(objective, v)-formula[i//2, i%2]))
              for i, v in enumerate(variables)]
    row = w*sp.ones(2, 1)
    h = 2 + (row.T*row)[0] - 2*sum(v*v for v in variables)
    # For N=M=2 the adjacent inversion penalty has one term.
    order = w[1, 0]*w[0, 1]
    eigen = lambda f: {str(k): int(v) for k, v in sp.hessian(f, variables).eigenvals().items()}
    ppm_eigen, order_eigen = eigen(h), eigen(order)
    assert errors == ['0']*4
    assert ppm_eigen == {'-4': 2, '0': 2}
    assert order_eigen == {'-1': 1, '1': 1, '0': 2}
    return dict(sympy=sp.__version__, real_W_complex_data_gradient_errors=errors,
                ppm_hessian_eigenvalues=ppm_eigen, order_hessian_eigenvalues=order_eigen,
                passed=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Verify existing evidence without writing')
    args = parser.parse_args()
    result = checks()
    if args.check:
        recorded = json.loads((OUT/'symbolic_checks.json').read_text())
        assert {k: v for k, v in result.items() if k != 'sympy'} == {
            k: v for k, v in recorded.items() if k != 'sympy'}
    else:
        with (OUT/'symbolic_checks.json').open('x') as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
