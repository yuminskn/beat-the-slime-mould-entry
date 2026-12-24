Practice score: 72.8 (Berlin 46.8, Madrid 67.4, Seoul 60.4, Vienna 75.6, Warsaw 114.0; real railway beaten in 5 of 5 cities)
Recipe: candidate nodes at the peaks plus densest populated cells, then greedy edge addition trading track length against population coverage, peak-pair detour and bridge kilometres with penalties that ramp up as adaptive targets approach. Four deterministic starts are pruned, Steiner-node-relocated and coverage-repaired, and the shortest feasible network wins.
Change that saved the most track: separating the bridgeless peak core from coverage spurs — spurs carrying no peak are free under the cut-off test, so coverage is bought with short dead-end spurs instead of loops.
Where it will fail: a city whose real railway coverage is far from what its density predicts — much higher (compact, heavily invested networks) risks missing the coverage test, much lower wastes track chasing coverage the real railway never had.

entry.py is run as: python entry.py city.json network.json
