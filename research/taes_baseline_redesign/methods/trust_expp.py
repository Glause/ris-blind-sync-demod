"""Sparse, analytic trust-constr inner-solver control; not a blind receiver."""
import time
import numpy as np
from scipy import sparse
from scipy.optimize import minimize,LinearConstraint
from ..fmincon_math import objective_gradient,control_path
from ..objective import Problem,evaluate_hard


def diamond(m):
    i=sparse.eye(m,format='csr');A=sparse.bmat([[i,i],[i,-i],[-i,i],[-i,-i]],format='csr')
    return A,LinearConstraint(A,-np.inf,np.ones(4*m))


def hessian(x,g,lam,alpha=6.):
    m=len(x);D=sparse.diags([-np.ones(max(0,m-1)),np.ones(max(0,m-1))],[0,1],shape=(max(0,m-1),m),format='csr') if m>1 else sparse.csr_matrix((0,1))
    H=sparse.diags(abs(g)**2*abs(x)**2-lam)+alpha*(D.T@D)
    return sparse.block_diag([H,H],format='csr')


def solve_window(y,x,k,*,seconds=30.,maxiter=50,gtol=1e-6,method='trust-constr'):
    from ris_blind_sync.solver.core import hard_quantize
    started=time.perf_counter();p=Problem(y,x);window=p.window(k)
    ctx=control_path(window,p.x);prep=time.perf_counter()-started
    m=ctx['initial'].copy();g=ctx['g0'];A,constraint=diamond(p.M)
    stages=[];status='completed_local';cg=0
    for outer in range(2):
        for inner,lam in enumerate(ctx['lambda_path'][outer]):
            if time.perf_counter()-started>=seconds:status='budget';break
            st=time.perf_counter();z0=np.r_[m.real,m.imag];H=hessian(p.x,g,lam)
            counts={'fun':0,'jac':0,'hess':0};trajectory=[]
            def fun(z):counts['fun']+=1;return objective_gradient(z,window,p.x,g,lam)[0]
            def jac(z):counts['jac']+=1;return objective_gradient(z,window,p.x,g,lam)[1]
            def hes(z):counts['hess']+=1;return H
            def callback(z,state=None):
                if state is not None:trajectory.append({'iteration':int(state.nit),'objective':float(state.fun),'violation':float(state.constr_violation)})
                return time.perf_counter()-started>=seconds
            options={'maxiter':maxiter,'gtol':gtol,'xtol':1e-10,'barrier_tol':1e-8,'sparse_jacobian':True} if method=='trust-constr' else {'maxiter':maxiter,'ftol':gtol}
            r=minimize(fun,z0,method=method,jac=jac,hess=hes if method=='trust-constr' else None,
                       constraints=[constraint],callback=callback,options=options)
            m=r.x[:p.M]+1j*r.x[p.M:];violation=float(max(0.,np.max(A@r.x-1)))
            cg+=int(getattr(r,'cg_niter',0))
            stages.append(dict(outer=outer,stage=inner,lambda_value=float(lam),gain=[float(g.real),float(g.imag)],
                before=objective_gradient(z0,window,p.x,g,lam)[0],after=float(r.fun),counts=counts,
                status=int(r.status),success=bool(r.success),message=str(r.message),optimality=float(getattr(r,'optimality',np.nan)),
                violation=violation,cg_iterations=int(getattr(r,'cg_niter',0)),seconds=time.perf_counter()-st,trajectory=trajectory))
            if not np.isfinite(m).all() or violation>1e-6:status='infeasible_or_numerical';break
            if time.perf_counter()-started>=seconds:status='budget';break
        if status!='completed_local':break
        g=np.vdot(m,np.conj(p.x)*window)/(np.vdot(m,abs(p.x)**2*m)+1e-8)
    if status=='completed_local' and any(not s['success'] for s in stages):status='completed_schedule_with_nonconvergence'
    hard=hard_quantize(m);ev=evaluate_hard(p,k,hard)
    return dict(method='SciPy-TrustConstr-EXPP',status=status,k=k,hard=hard,gain=ev.gain,objective=ev.objective,
        continuous=m,internal_gain=g,stages=stages,seconds=time.perf_counter()-started,preparation_seconds=prep,
        complete_homotopy=len(stages)==120,coverage=None,cg_iterations=cg,global_certificate=False,
        continuous_comparison_objective=objective_gradient(np.r_[m.real,m.imag],window,p.x,ctx['gain'],ctx['lambda_path'][-1,-1])[0],
        reference_continuous=ctx['continuous'],reference_gain=ctx['gain'],
        reference_continuous_comparison_objective=objective_gradient(np.r_[ctx['continuous'].real,ctx['continuous'].imag],window,p.x,ctx['gain'],ctx['lambda_path'][-1,-1])[0],lambda_path=ctx['lambda_path'])
