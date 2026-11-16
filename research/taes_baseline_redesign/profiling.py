"""A1 finite algebraic profiling; no simulator, dataset, or checkpoint access."""
import argparse,json,os,platform,sys,tracemalloc,resource
from pathlib import Path
from time import perf_counter
import numpy as np
from .interfaces import jsonable
from .methods.am_dp import solve_window,AMConfig
from .methods.ga import solve as ga,GAConfig
from .methods.full_delay import solve as scan,expp_window,EXPPConfig


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    rng=np.random.default_rng(20261117)
    affinity=os.sched_getaffinity(0);cpu=min(affinity);os.sched_setaffinity(0,{cpu})
    rows=[]
    try:
        for n,m in [(12,5),(3200,320)]:
            y=rng.normal(size=n)+1j*rng.normal(size=n);x=np.exp(1j*rng.normal(size=m))
            calls={'am_dp':lambda:solve_window(y,x,0,AMConfig(starts=2,max_iterations=2)),
                   'ga':lambda:ga(y,x,GAConfig(population=8,generations=1)),
                   'expp_window':lambda:expp_window(y,x,0,EXPPConfig())}
            if n==12:calls['small_scan']=lambda:scan(y,x)
            for name,call in calls.items():
                call();times=[];last=None
                for _ in range(3):
                    start=perf_counter();last=call();times.append(perf_counter()-start)
                tracemalloc.start();call();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                rows.append(dict(method=name,N=n,M=m,repeats=3,warmups=1,
                                 mean_ms=float(np.mean(times)*1000),p50_ms=float(np.median(times)*1000),
                                 p95_ms=float(np.percentile(times,95)*1000),python_traced_peak_bytes=peak,
                                 work=last.work,phase_timing=last.timing,status=last.status.value))
        try:
            from threadpoolctl import threadpool_info
            blas=threadpool_info()
        except ImportError:blas='threadpoolctl unavailable; environment and affinity recorded'
        cpu_model=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown')
        data=dict(scope='A1 micro profiling only; no SNR benchmark or algorithm speed claim',cpu_model=cpu_model,
                  pinned_cpu=cpu,python=sys.version,numpy=np.__version__,platform=platform.platform(),
                  thread_environment={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']},
                  blas=blas,JIT=False,model_loading='none',
                  timing='includes initialization and output construction; excludes input construction, imports, warmup, disk/logging; memory sampling is a separate call',
                  memory='tracemalloc peak; excludes untracked native allocations and subprocesses; no subprocesses used',
                  process_lifetime_peak_RSS_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=rows)
        Path(args.output).write_text(json.dumps(jsonable(data),indent=2)+'\n')
    finally:os.sched_setaffinity(0,affinity)


if __name__=='__main__':main()
