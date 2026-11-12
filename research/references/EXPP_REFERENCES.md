# EXPP references

## Part I
- Local target filename: expp_pt1-TSP.pdf
- Upstream PDF: https://www1.se.cuhk.edu.hk/~manchoso/papers/expp_pt1-TSP.pdf
- Main relevance: exact penalty for constant-modulus optimization, convex-hull relaxation, extreme-point promotion, projected optimization, and homotopy continuation.
- Project relevance: the QPSK vector is a constant-modulus vector whose entries lie at the four vertices of a diamond. The fixed-gain modulation subproblem has a convex quadratic data/smoothness objective, so the convex-objective homotopy initialization and parameter normalization must be checked against Part I.

## Part II
- Local target filename: expp_pt2-TSP.pdf
- Upstream PDF: https://www1.se.cuhk.edu.hk/~manchoso/papers/expp_pt2-TSP.pdf
- Main relevance: error bounds and exact-penalty constructions for structured matrix sets, including partial permutation matrices (PPM) and size-constrained assignment matrices (SAM).
- Project relevance: an N-by-M window-selection matrix can be relaxed to a product of column simplices and regularized with the EXPP-II PPM/SAM penalty. Additional radar-specific constraints are needed to ensure selected samples form one contiguous, time-ordered pulse window.

## Required local acquisition
Codex should download both exact PDFs into this directory, then:
1. Verify with file.
2. Record page counts and metadata with pdfinfo.
3. Extract text with pdftotext to sibling TXT files.
4. Record SHA-256 hashes in SHA256SUMS.
5. Do not edit, compress, or re-render the source PDFs.

Before adding formal bibliography entries, extract exact authors, title, journal, volume, issue, pages, year, and DOI from the PDF first pages. Do not infer missing fields from filenames.
