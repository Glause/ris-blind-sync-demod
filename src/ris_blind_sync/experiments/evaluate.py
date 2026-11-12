"""Matched-seed evaluation of mathematical and CNN-assisted estimators."""
import argparse
from pathlib import Path
import numpy as np
from ..config import SimulationConfig
from ..simulation import generate_synthetic_case
from ..solver.candidate_search import A2_FINAL_PRESET, solve_joint
from ..solver.core import best_phase_acc, hard_quantize, ls_expp_i, m_sign_init
from ..learning.inference import load_correction_model, correct_window
from ..evaluation.metrics import paired_bootstrap_difference

def run(samples=200, checkpoint=None, seed_start=9999):
    model=device=None
    if checkpoint: model,device=load_correction_model(checkpoint)
    paired={str(s):{"math":[],"cnn":[]} for s in (-4,-2,0,2,4,6)}
    for snr in (-4,-2,0,2,4,6):
        for i in range(samples):
            c=generate_synthetic_case(SimulationConfig(snr_db=float(snr),seed=seed_start+i))
            y,x,m_true=c["y"],c["x"],c["m_true"]
            result=solve_joint(y,x,**A2_FINAL_PRESET)
            a,_=best_phase_acc(result["m_est_hard"],m_true); paired[str(snr)]["math"].append(a)
            if model is not None:
                k,_=correct_window(model,device,y,x,result["k_est"])
                m,_=ls_expp_i(y[k:k+len(x)],x,m_sign_init(y[k:k+len(x)],x),
                    alpha_tv=A2_FINAL_PRESET["alpha_tv"],outer_iter=A2_FINAL_PRESET["ls_outer"],
                    inner_iter=A2_FINAL_PRESET["ls_inner"])
                b,_=best_phase_acc(hard_quantize(m),m_true); paired[str(snr)]["cnn"].append(b)
        row=paired[str(snr)]
        msg=f"SNR={snr:>3} dB math={np.mean(row['math']):.3f}%"
        if model is not None: msg+=f" cnn={np.mean(row['cnn']):.3f}%"
        print(msg)
    if model is not None:
        for snr,row in paired.items():
            print("paired bootstrap",snr,paired_bootstrap_difference(row["math"],row["cnn"]))
    return paired

def main():
    p=argparse.ArgumentParser(); p.add_argument("--samples",type=int,default=200)
    p.add_argument("--checkpoint",type=Path); p.add_argument("--seed-start",type=int,default=9999)
    a=p.parse_args(); run(a.samples,a.checkpoint,a.seed_start)
if __name__=="__main__": main()
