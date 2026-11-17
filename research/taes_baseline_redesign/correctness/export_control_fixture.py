"""Export only independent arrays and original-Python-kernel controls for MATLAB."""
from pathlib import Path
import json
import numpy as np
from research.taes_baseline_redesign.fmincon_math import control_path


def main():
    rng=np.random.default_rng(20261117);rows=[]
    encode=lambda a:{'real':np.asarray(a).real.tolist(),'imag':np.asarray(a).imag.tolist()}
    for m in [1,2,3,4,320]:
        x=np.exp(1j*rng.normal(size=m));y=rng.normal(size=m)+1j*rng.normal(size=m)
        ctx=control_path(y,x)
        rows.append(dict(M=m,y=encode(y),x=encode(x),initial=encode(ctx['initial']),g0=encode(ctx['g0']),
                         lambda_path=ctx['lambda_path'].tolist(),native_continuous=encode(ctx['continuous']),native_gain=encode(ctx['gain'])))
    p=Path(__file__).resolve().parents[1]/'reports/fmincon_python_control.json'
    p.write_text(json.dumps({'scope':'algebraic control only, not fmincon output','cases':rows},indent=2)+'\n')


if __name__=='__main__':main()
