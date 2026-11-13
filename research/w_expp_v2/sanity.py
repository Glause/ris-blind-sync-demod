"""Initialize the exclusive result root after independent mathematical gates."""
import json
import argparse
import subprocess
import sys
import numpy as np
import sympy as sp
from .common import ROOT,HERE,OUT,write_json,sha,provenance
from .model import penalty,objective_gradient,hessian_product,gram_product


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume-setup',action='store_true');args=parser.parse_args()
    if args.resume_setup:
        assert not (OUT/'sanity.json').exists()
        assert '8 passed' in (OUT/'correctness_gate.txt').read_text()
    else:
        OUT.mkdir(parents=True,exist_ok=False)
        result=subprocess.run([sys.executable,'-m','pytest','-q',str(HERE/'test_model.py')],cwd=ROOT,text=True,capture_output=True)
        with (OUT/'correctness_gate.txt').open('x') as f:f.write(result.stdout+result.stderr)
        assert result.returncode==0,result.stdout+result.stderr
    # Exact polynomial pullback and Hessian, independent of floating-point tests.
    z=sp.symbols('u0:4',real=True);u=sp.Matrix(z);m=3;l=4
    g=sp.Matrix(l,l,lambda i,j:max(m-abs(i-j),0))
    h=m+(u.T*g*u)[0]-2*m*(u.T*u)[0]
    derivative=sp.Matrix([sp.diff(h,zi) for zi in z])
    assert derivative==2*g*u-4*m*u
    assert sp.hessian(h,z)==2*g-4*m*sp.eye(l)
    pair=sum(2*(m+g[i,j])*z[i]*z[j] for i in range(l) for j in range(i+1,l))
    assert sp.simplify(h-pair+m*(sum(z)-1)*(sum(z)+1))==0
    rng=np.random.default_rng(79);maxerr={}
    for kind in ['none','one_d','double_one_d','structured','half_structured']:
        errors=[]
        for _ in range(20):
            v=rng.normal(size=12)+1j*rng.normal(size=12);a=rng.dirichlet(np.ones(12));d=rng.normal(size=12);d/=np.linalg.norm(d);eps=1e-6
            fd=(objective_gradient(a+eps*d,v,3,.3,kind)[0]-objective_gradient(a-eps*d,v,3,.3,kind)[0])/(2*eps)
            analytic=objective_gradient(a,v,3,.3,kind)[1]@d
            errors.append(abs(fd-analytic)/max(1.,abs(fd),abs(analytic)))
        maxerr[kind]=max(errors)
    assert max(maxerr.values())<1e-7
    d=np.r_[np.ones(6),-np.ones(6)]
    write_json(OUT/'sanity.json',dict(passed=True,provenance=provenance(),finite_difference_max_relative_errors=maxerr,
        exact_sympy_pullback_and_hessian=True,sympy=sp.__version__,
        tangent_indefiniteness_example=dict(M=3,L=12,d=d.tolist(),d_Q_d=float(d@gram_product(d,3)-6*(d@d))),
        references={p.name:sha(p) for p in (ROOT/'research/references').glob('*.pdf')}))
    tree=subprocess.check_output(['git','ls-tree','-r','e70b3c3'],cwd=ROOT,text=True)
    with (OUT/'protected_baseline_tree.txt').open('x') as f:f.write(tree)
    print(json.dumps(json.loads((OUT/'sanity.json').read_text()),indent=2))


if __name__=='__main__':main()
