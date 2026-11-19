"""CNN residual-correction inference."""
import numpy as np
import torch
from .cnn import CNN1D, OFFSET_RADIUS
from .features import build_iq_context


def load_correction_model(checkpoint, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = CNN1D().to(device)
    state = torch.load(str(checkpoint), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, device


@torch.inference_mode()
def correct_window(model, device, y, x, mathematical_delay):
    """Correct the final mathematical delay estimate, returning (delay, residual)."""
    feature = build_iq_context(y, x, mathematical_delay)
    logits = model(torch.from_numpy(feature[None]).to(device))
    residual = int(logits.argmax(dim=1).item()) - OFFSET_RADIUS
    corrected = int(np.clip(mathematical_delay + residual, 0, len(y) - len(x)))
    return corrected, residual
