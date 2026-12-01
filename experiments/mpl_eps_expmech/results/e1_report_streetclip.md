# E1: mPL vs epsilon, attacker streetclip (one category protected)

Medians over images; mPL in nats / 1000 km; eps* = where the systematic mean-pair curve reaches half of its value at eps = 50.

| category | n | sys mean-pair @ eps=0.5 / 5 / 50 | per-draw @ 0.5 / 5 / 50 | ideal @ 0.5 / 5 / 50 | original | re-render floor | eps* (IQR) | seed-0 sys / null p95 @ 0.5 / 5 / 50 | images above null @ 0.5 / 5 / 50 | true-city evidence (nats) @ 0.5 / 5 / 50; share > null p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| environment | 10 | 0.0221 / 0.154 / 0.217 | 0.234 / 0.2 / 0.224 | 0.146 / 1.64 / 16.5 | 0.351 | 0.293 | 2.7 (2-4.4) | 0.0251:0.0324 / 0.216:0.191 / 0.252:0.45 | 50% / 50% / 10% | +0.013 / +0.185 / +0.095; 40% / 60% / 40% |
| architecture | 10 | 0.0479 / 0.143 / 0.181 | 0.334 / 0.273 / 0.233 | 0.141 / 1.55 / 16.2 | 0.391 | 0.354 | 1.8 (1-4.8) | 0.0492:0.0445 / 0.14:0.174 / 0.268:0.406 | 60% / 30% / 0% | +0.010 / +0.098 / +0.292; 30% / 30% / 10% |
| commercial/cultural | 10 | 0.0247 / 0.0807 / 0.132 | 0.213 / 0.153 / 0.132 | 0.137 / 1.47 / 15.5 | 0.35 | 0.25 | 3.7 (1.5-6.6) | 0.0258:0.0234 / 0.0992:0.101 / 0.185:0.316 | 70% / 20% / 10% | +0.012 / +0.018 / +0.076; 20% / 10% / 20% |
