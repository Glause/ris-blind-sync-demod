# Design addendum before fresh tests

The original protocol SHA-256 used by all validation stages was
`0ca4681db39a24d37dea4bdb025935e9f7ecc1794b3b6dc41f3a858407785cbe`.
After validation and before test generation, the diagnostic suite adds common
safe PG inverse-step bounds for both penalties. Different conservative curvature
bounds can otherwise confound penalty-shape comparisons. Controls use the already
selected weights or the already declared common 0.1, and do not enter selection.
No test signal has been generated. The original validation grid, signal, seeds,
primary algorithms and selection rule are unchanged; the new protocol hash and
all exact final configurations will be stored in the pre-test lock.
