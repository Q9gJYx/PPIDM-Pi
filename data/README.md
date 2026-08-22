# Data directory

**Empty by design.** No recordings, no derived cohort, no checkpoints.

The manuscript's cohorts come from MIMIC-IV-ECG v1.0 linked to MIMIC-IV
laboratory events. That distribution requires credentialed PhysioNet access and
completion of CITI human-subjects training, and its data use agreement forbids
redistribution, so nothing derived from it can be shipped here.

Nothing needs to be. The scaffold is a synthetic ODE, so the demo notebook, the
smoke test and the geometry script all run with no data at all. Synthetic beats
come from `ppidm_pi.simulate.simulate_cohort`, which is not a stand-in for MIMIC
and produces no number that appears in the paper.

See [`../docs/datasets.md`](../docs/datasets.md) for the access route, the
linkage and split protocol, and the expected on-disk shape if you do have access.
