"""Train the mixture-centre CNN; split by original record before view expansion."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from ..config import SimulationConfig
from ..simulation import generate_synthetic_case
from ..solver.core import build_sliding_matrix, stci_coarse, expp_1d, m_sign_init
from ..solver.candidate_search import A2_FINAL_PRESET, solve_joint
from .cnn import CNN1D, OFFSET_RADIUS
from .features import build_iq_context

def build_groups(n_per_snr=600, snrs=(-4., -2., 0., 2.), seed_start=20000):
    groups, seed = [], seed_start
    for snr in snrs:
        for _ in range(n_per_snr):
            c = generate_synthetic_case(SimulationConfig(snr_db=float(snr), seed=seed)); seed += 1
            y, x = c["y"], c["x"]; k_true = c["n_delay_true_1based"]-1
            Y = build_sliding_matrix(y, len(x)); k0 = stci_coarse(Y, x)
            m0 = m_sign_init(Y[:, k0], x)
            _, k_raw = expp_1d(Y, x, m0, k0, max(1, int(len(x)*.5)), n_iter=30)
            k_math = solve_joint(y, x, **A2_FINAL_PRESET)["k_est"]
            views=[]
            for center in (int(k_raw), int(k_math)):
                label=int(np.clip(k_true-center, -OFFSET_RADIUS, OFFSET_RADIUS))+OFFSET_RADIUS
                views.append((build_iq_context(y, x, center), label))
            groups.append(views)
    return groups

def train(output, epochs=15, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups=build_groups()
    order=torch.randperm(len(groups), generator=torch.Generator().manual_seed(seed)).tolist()
    split=int(.85*len(groups))
    train_groups=[groups[i] for i in order[:split]]
    val_groups=[groups[i] for i in order[split:]]
    def expand(gs):
        xs=np.stack([v[0] for g in gs for v in g])
        ys=np.asarray([v[1] for g in gs for v in g], dtype=np.int64)
        return TensorDataset(torch.from_numpy(xs), torch.from_numpy(ys))
    train_set,val_set=expand(train_groups),expand(val_groups)
    train_loader=DataLoader(train_set,batch_size=64,shuffle=True)
    val_loader=DataLoader(val_set,batch_size=256)
    model=CNN1D().to(device); optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    criterion=nn.CrossEntropyLoss(); best=-1.; best_state=None
    for epoch in range(epochs):
        model.train(); total=0.
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x),y); loss.backward(); optimizer.step(); total+=loss.item()*len(y)
        model.eval(); correct=count=mae=0
        with torch.inference_mode():
            for x,y in val_loader:
                pred=model(x.to(device)).argmax(1).cpu()
                correct+=int((pred==y).sum()); mae+=int((pred-y).abs().sum()); count+=len(y)
        acc=correct/count
        print(f"epoch={epoch+1:02d} loss={total/len(train_set):.5f} val_acc={acc:.4f} val_offset_mae={mae/count:.4f}")
        if acc>best:
            best=acc; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state is None: raise RuntimeError("No checkpoint was produced.")
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True); torch.save(best_state,output)
    print(f"checkpoint={output} best_validation_accuracy={best:.4f}")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=Path("checkpoints/cnn_delay_corrector.pth"))
    p.add_argument("--epochs",type=int,default=15); p.add_argument("--seed",type=int,default=0)
    a=p.parse_args(); train(a.output,a.epochs,a.seed)
if __name__=="__main__": main()
