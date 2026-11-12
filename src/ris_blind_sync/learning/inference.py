"""CNN residual-correction inference."""
from pathlib import Path
import numpy as np
import torch
from .cnn import CNN1D, OFFSET_RADIUS
from .features import build_iq_context

def load_correction_model(checkpoint, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = CNN1D().to(device)
    model.load_state_dict(torch.load(str(checkpoint), map_location=device, weights_only=True))
    model.eval()
    return model, device

@torch.inference_mode()
def correct_window(model, device, y, x, k_math):
    """The correction centre is the final mathematical estimate k_math."""
    feature = build_iq_context(y, x, k_math)
    logits = model(torch.from_numpy(feature[None]).to(device))
    delta = int(logits.argmax(1).item()) - OFFSET_RADIUS
    k = int(np.clip(k_math + delta, 0, len(y)-len(x)))
    return k, delta
