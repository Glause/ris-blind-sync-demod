import torch
import torch.nn as nn
import torch.nn.functional as F


class RhombusProjector(nn.Module):
    """Project complex tensor onto |Re|+|Im|<=1 set."""

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zr = z.real
        zi = z.imag
        l1 = torch.abs(zr) + torch.abs(zi)
        scale = torch.clamp(1.0 / (l1 + 1e-8), max=1.0)
        return torch.complex(zr * scale, zi * scale)


class EXPPILayer(nn.Module):
    """
    Single unfolded LS-EXPP-I layer.
    Stable version:
    - bounded step size
    - positive TV weight
    - physically-structured gradient update
    """

    def __init__(self):
        super().__init__()
        self.raw_step = nn.Parameter(torch.tensor(-0.2, dtype=torch.float32))
        self.raw_tv = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
        self.projector = RhombusProjector()

    def forward(self, m, absx2, Xy, DDm, k_scalar, ddm_norm2):
        step = torch.sigmoid(self.raw_step)
        tv_weight = F.softplus(self.raw_tv)

        grad = (
            (torch.abs(k_scalar) ** 2).unsqueeze(-1) * absx2 * m
            - torch.conj(k_scalar).unsqueeze(-1) * Xy
            + tv_weight * torch.einsum("ij,bj->bi", DDm, m)
        )

        lx = torch.max(absx2, dim=-1).values
        lmax = (torch.abs(k_scalar) ** 2) * lx + tv_weight * ddm_norm2 + 1e-8
        beta = step / lmax

        m_next = m - beta.unsqueeze(-1) * grad

        rot = torch.exp(1j * torch.tensor(torch.pi / 4, device=m.device, dtype=torch.float32))
        m_rot = rot * m_next
        bound = torch.tensor(2 ** -0.5, device=m.device, dtype=m_rot.real.dtype)
        r = torch.clamp(m_rot.real, -bound, bound)
        i = torch.clamp(m_rot.imag, -bound, bound)
        m_proj = torch.conj(rot) * torch.complex(r, i)

        return self.projector(m_proj)


class EXPPUnfoldingNet(nn.Module):
    """
    V2 unfolding backbone for modulation recovery under aligned window.

    Design note:
    - Window localization stays mathematical (EXPP optimizer).
    - This network only refines modulation estimate m.
    - It can start either from sign-init or a math-provided init m_init.
    """

    def __init__(self, M: int, num_layers: int = 8):
        super().__init__()
        self.M = M
        self.layers = nn.ModuleList([EXPPILayer() for _ in range(num_layers)])

        D = torch.eye(M)
        D1 = D[1:, :]
        D1 = torch.cat([D1, torch.zeros(1, M)], dim=0)
        Dm = -torch.eye(M) + D1
        DDm = Dm.t() @ Dm
        self.register_buffer("DDm", DDm.to(torch.complex64), persistent=True)
        self.register_buffer("ddm_norm2", torch.linalg.norm(DDm, ord=2).real.to(torch.float32), persistent=True)

    def forward(self, y_aligned: torch.Tensor, x: torch.Tensor, m_init: torch.Tensor | None = None):
        absx2 = (torch.abs(x) ** 2).to(torch.float32)
        Xy = (torch.conj(x) * y_aligned).to(torch.complex64)

        if m_init is None:
            m = (torch.sign(y_aligned.real) + 1j * torch.sign(y_aligned.imag)).to(torch.complex64)
            zero_mask = (m.real == 0) & (m.imag == 0)
            m = torch.where(zero_mask, torch.ones_like(m), m)
        else:
            m = m_init.to(torch.complex64)

        num = torch.sum(torch.conj(m) * Xy, dim=-1)
        den = torch.sum(torch.conj(m) * (absx2.to(torch.complex64) * m), dim=-1) + 1e-8
        k_scalar = num / den

        for layer in self.layers:
            m = layer(m, absx2, Xy, self.DDm, k_scalar, self.ddm_norm2)
            num = torch.sum(torch.conj(m) * Xy, dim=-1)
            den = torch.sum(torch.conj(m) * (absx2.to(torch.complex64) * m), dim=-1) + 1e-8
            k_scalar = num / den

        return m, k_scalar
