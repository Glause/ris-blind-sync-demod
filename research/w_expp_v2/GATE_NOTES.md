# Correctness gate notes

The first eight-test run had two failures before any experimental evaluation:
(1) a zero-penalty comparison used relative tolerance alone; two expressions at
machine zero differed by 1.33e-16. The reference comparison now includes 1e-13
absolute tolerance. (2) the production STCI special branch Q=1 uses cumulative
sums rather than one-sample moving sums. The matrix-free implementation now
preserves that branch exactly. Actual experiment M=320 has Q=6. Neither issue
was handled by changing the simulation, method objective, or test seeds.

The persisted numerical gate then passed eight tests. The first symbolic setup
used structural `==` on equivalent factorizations; this was changed to exact
`simplify(difference)==0`. Setup resumed without replacing the passed numerical
log. No validation or test signal had been generated.
