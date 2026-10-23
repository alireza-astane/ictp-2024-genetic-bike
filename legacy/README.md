# Legacy: the original workshop code

This folder holds the code written by the team (Alireza Astane, Milan Kočí, Aref Ghorbani, ikemmerer) during the
ICTP workshop group project (SMR 3696, 2024), **unchanged**, for reference and for the speed comparison in
`scripts/benchmark_legacy.py`.

It is not maintained and is not used by the `genetic_bike` package. The reasons for the rewrite are explained in
the [development notes](../docs/development.md#history) and in Sections 4.4 and 7 of the report: an O(10⁶)
ground search in every step, an integrator missing a factor Δt, wheels sinking into the ground, and a GA
that was never connected to the simulator.
