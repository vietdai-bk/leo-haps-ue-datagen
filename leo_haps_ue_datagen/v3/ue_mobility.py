"""UE trajectories, classes and demand for one v3 episode (one seeded realization).

Positions reuse the repo's Markov mobility (leo_haps_ue_datagen.haps_ue.simulate_ue: stationary /
pedestrian / vehicle, reflecting disc). Classes: 0 critical, 1 important, 2 normal.
"""
import numpy as np

from leo_haps_ue_datagen.haps_ue import simulate_ue


def generate(c, rng):
    # Draw order is fixed so that changing class fractions or rates never moves the trajectories.
    sim = simulate_ue(n_ue=c.ues, n_steps=c.slots, dt_s=c.dt_s, radius_m=c.ue_radius_m, p_critical=0.0,
                      seed=int(rng.integers(2**63)))
    p = [c.critical_fraction, c.important_fraction, 1 - c.critical_fraction - c.important_fraction]
    ue_class = rng.choice(3, size=c.ues, p=p).astype(np.int64)
    ue_class[:min(3, c.ues)] = np.arange(min(3, c.ues))  # every class present in every episode
    factor = rng.uniform(0.8, 1.2, c.ues)                 # per-episode demand factor
    rate = np.array([c.rate_c_bps, c.rate_i_bps, c.rate_n_bps])[ue_class] * factor
    return dict(ue_en=sim['pos'], ue_class=ue_class, required_rate_bps=np.broadcast_to(rate, (c.slots, c.ues)).copy())
