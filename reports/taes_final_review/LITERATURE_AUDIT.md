# Full-text and metadata audit before Phase 4 prose

1. Zhang/Coutts/Thompson: downloaded the complete accepted manuscript from
   Edinburgh Research Explorer (16 PDF pages including repository cover).
   Its title is *Blind Parameter Estimation...*; current IEEE-deposited Crossref
   and OpenAlex metadata use *Uninformed Parameter Estimation...*, volume 61(1),
   pp.135–150, 2025, DOI 10.1109/TAES.2024.3445321. The accepted version was
   posted in August 2024. Use the current published metadata and disclose the
   version distinction here. Section II/p.3 explicitly assumes rough start
   synchronization; Sections III–IV develop Hough/NC-DCFT and explicit/integrated
   symbol-rate estimates. This is not the same unknown set as known-chirp
   integer-delay plus two-bit RIS-sequence recovery. The prior work also includes
   pulse shaping not studied in the current simulation; do not claim general
   superiority or novelty simply from the word blind.
2. Xu et al.: read the complete local author draft under `ref/` (hash in
   fulltext_manifest.json). It has 13 pages and an earlier four-author cover;
   the verified published metadata have five authors including Zhibin Chen,
   TAP 73(8),5993–6007,2025. Cite published metadata but restrict technical
   distinctions to the read author's formulation. Eq.(5) is aligned y=kappa Xm+n;
   Eqs.(9),(12) use SQUARED L2 differences plus an imaginary-part constraint and
   constant-modulus relaxation. The draft calls this total variation. Therefore
   the existing prose must not imply COA necessarily uses L1 TV. Its AM/ADMM
   and 1-bit measured PSS experiments should be distinguished from our convex
   diamond/negative-norm updates and synthetic unknown-delay task. Do not borrow
   its measured-data validation for the current paper.
3. Guo et al.: read the complete published 12-page local PDF, Sensors Journal
   25(15),28585–28596,2025, DOI10.1109/JSEN.2025.3582073. Eqs.(13)–(17) use
   complex-circle constraints, quadratic differences and polynomial alphabet
   penalties; Algorithms1–2 use Riemannian CG and homotopy. Section IV explicitly
   says homotopy has no global-optimality guarantee. Do not repeat informal
   convexity/global-optimum language as a theorem. Different optimization geometry
   and explicit delay uncertainty are the grounded distinctions, not a false
   L1-versus-L2 characterization.
4. Liu et al. Part I/II: exact author PDFs were downloaded independently into
   this report directory, without touching the independent W branch. The
   publication metadata are TSP72:4541–4556 and4557–4572 (2024), DOIs
   10.1109/TSP.2024.3458008 and **10.1109/TSP.2024.3458015**. An initially
   guessed adjacent DOI was rejected by the registry and is not used. Part I
   Sec.III/IV gives concave-minimization/error-bound conditions; Part II separates
   stage/inner loops and applies domain-specific bounds. Cite for EXPP foundations,
   not convergence of this finite outer receiver. No W experiments enter the paper.
5. Klauder/Price/Darlington/Albersheim: complete primary 64-page scan and its
   archival OCR retrieved from archive.org/bstj39-4-745. The initial filename
   touchtone_hf was rejected: its table of contents mentioned chirp but its body
   was a different article. Section3.3/Eqs.(35)–(44) of the correct primary paper
   derive the matched-filter/correlation standard. Use as classical known-waveform
   background, not as a joint RIS demodulator. Metadata: BSTJ39(4):745–808,1960,
   DOI10.1002/j.1538-7305.1960.tb03942.x. Doppler discussion there is NOT imported
   into the present mathematical model or claimed as a tested condition.

Additional modelling nomenclature check: the nominal `f_modulation=1 MHz`
setting enters `n_split=2*Tp*f_modulation`; actual block duration is 20/fs=0.5us
(16 states over8us). Do not call it a 1-Msymbol/s state update. Preserve the
generator and state the actual hold interval in both languages.

Only references actually discussed will be added. Download attempts, registry
responses, accepted-versus-published differences and original hashes are retained.
