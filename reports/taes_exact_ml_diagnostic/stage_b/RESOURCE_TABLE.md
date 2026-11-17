# Validation-only resource table

Each row: two validation record seeds, three fresh-process repeats each; empirical percentiles only. Not six independent signals or a formal test. Timing excludes interpreter/import/input and I/O; disclosed setup/algebra warmup separate.

| M | Physical phase | Method | Mean/P50/P95 ms | Corr mean ms | Inner mean ms | Sampled peak mean/P95 MiB | Increment mean MiB |
|---|---|---|---|---|---|---|---|
|160|positive_real|Exact complex|453.85/447.84/482.89|1.853|451.52|40.29/40.71|4.75|
|160|positive_real|Exact positive|89.29/89.70/90.30|1.812|87.02|39.70/39.93|4.34|
|160|positive_real|Full-delay EXPP-I|4919.96/4847.87/5235.18|N/A|N/A|171.68/179.10|2.90|
|160|positive_real|Proposed|92.14/91.19/96.12|N/A|N/A|43.34/43.51|7.96|
|160|uniform_phase|Exact complex|493.07/456.15/631.25|1.730|490.88|40.51/40.72|4.96|
|160|uniform_phase|Full-delay EXPP-I|4782.91/4723.84/5066.04|N/A|N/A|169.91/170.12|2.78|
|160|uniform_phase|Proposed|93.04/92.53/95.85|N/A|N/A|43.50/43.67|7.99|
|320|positive_real|Exact complex|1166.48/1155.74/1218.29|14.795|1151.08|51.66/51.94|16.20|
|320|positive_real|Exact positive|377.93/253.60/802.45|124.176|253.18|51.14/51.38|15.67|
|320|positive_real|Full-delay EXPP-I|10857.91/10997.07/11414.06|N/A|N/A|235.99/236.83|68.87|
|320|positive_real|Proposed|743.18/418.71/1981.27|N/A|N/A|104.15/105.42|68.80|
|320|uniform_phase|Exact complex|1201.32/1173.63/1283.59|4.517|1196.33|51.64/51.86|16.16|
|320|uniform_phase|Full-delay EXPP-I|10749.84/10726.05/10985.99|N/A|N/A|235.33/236.11|68.39|
|320|uniform_phase|Proposed|173.69/169.02/212.44|N/A|N/A|105.03/105.94|69.53|
