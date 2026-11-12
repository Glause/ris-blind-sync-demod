"""Throw-away: extract full text of the two reference PDFs under ref/ so we can
study how their EXPERIMENT sections are written. Outputs to sandbox/results/."""
import pymupdf
from pathlib import Path

ROOT = Path(r"d:\0gzh\RL_cbm_extract")
PDFS = {
    "ref1_deconv": ROOT / "ref" / "An_Optimization_based_Deconvolution_Approach_for_Recovering_Time_varying_Phase_Modulation_Signal_of_Metasurface.pdf",
    "ref2_homotopy": ROOT / "ref" / "Homotopy Manifold Optimization Algorithm for Extracting Multiplicative Phase Modulation Signals-郭子恒.pdf",
}
OUT = ROOT / "sandbox" / "results"
OUT.mkdir(parents=True, exist_ok=True)

for name, path in PDFS.items():
    doc = pymupdf.open(str(path))
    n = len(doc)
    parts = []
    for i, page in enumerate(doc):
        parts.append(f"\n\n[[PAGE {i+1}/{n}]]\n" + page.get_text())
    text = "".join(parts)
    dest = OUT / f"{name}.txt"
    dest.write_text(text, encoding="utf-8")
    # crude section map: lines that look like headings
    print(f"===== {name}: {n} pages, {len(text)} chars -> {dest.name} =====")
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if (low.startswith(("experiment", "simulation", "numerical", "result",
                            "validation", "performance", "conclusion",
                            "i.", "ii.", "iii.", "iv.", "v.", "vi."))
                and len(s) < 70):
            print("   HEAD?", s)
    doc.close()
