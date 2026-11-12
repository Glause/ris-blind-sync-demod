"""Repository command-line entry point."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))

def main():
    p=argparse.ArgumentParser(description="RIS-AmBC blind synchronization and 2-bit demodulation")
    sub=p.add_subparsers(dest="command",required=True)
    d=sub.add_parser("demo"); d.add_argument("--snr",type=float,default=0.0); d.add_argument("--seed",type=int,default=42)
    e=sub.add_parser("evaluate"); e.add_argument("--samples",type=int,default=200); e.add_argument("--checkpoint",type=Path)
    t=sub.add_parser("train-cnn"); t.add_argument("--output",type=Path,default=Path("checkpoints/cnn_delay_corrector.pth")); t.add_argument("--epochs",type=int,default=15)
    a=p.parse_args()
    if a.command=="demo":
        from ris_blind_sync import SimulationConfig,generate_synthetic_case,A2_FINAL_PRESET,solve_joint
        from ris_blind_sync.solver.core import best_phase_acc
        c=generate_synthetic_case(SimulationConfig(snr_db=a.snr,seed=a.seed))
        r=solve_joint(c["y"],c["x"],**A2_FINAL_PRESET)
        acc,_=best_phase_acc(r["m_est_hard"],c["m_true"])
        print(f"true_delay={c['n_delay_true_1based']} estimated_delay={r['k_est']+1} modulation_accuracy={acc:.3f}%")
    elif a.command=="evaluate":
        from ris_blind_sync.experiments.evaluate import run
        run(a.samples,a.checkpoint)
    elif a.command=="train-cnn":
        from ris_blind_sync.learning.train import train
        train(a.output,a.epochs)
if __name__=="__main__": main()
