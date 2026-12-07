import numpy as np
import pytest

torch = pytest.importorskip('torch')

from drl.am_ppo import Policy, gae
from drl.env import N_UE, RULES, Env, run_episode
from leo_haps_ue_datagen.v3 import config
from leo_haps_ue_datagen.v3.context import Context


@pytest.fixture(scope='module')
def env():
    return Env(Context(config.profile('paper_ku', slots=3, satellites=6, ues=12), 5, 'storm')._episode)


def test_stored_log_probability_is_reproduced_and_actions_are_allowed(env):
    torch.manual_seed(0)
    policy, obs, rows = Policy(), env.reset(), []
    while obs is not None:
        rows.append(policy.act(env, obs))
        assert obs['mask'][rows[-1]['a']] and rows[-1]['uf'].shape == (12, N_UE)
        assert rows[-1]['um'][np.arange(12), rows[-1]['x']].all()
        assert np.array_equal(env.x[env.order], rows[-1]['x'])
        obs, r, info = env.step()
        assert np.isfinite(r) and 0 <= info['qoe'] <= 1 + 1e-9
    b = {k: torch.as_tensor(np.stack([row[k] for row in rows])) for k in rows[0]}
    logp, ent, _ = policy.evaluate(b)
    assert torch.allclose(logp, b['logp'].float(), atol=1e-4)
    assert torch.isfinite(ent).all() and (ent >= 0).all()


def test_policy_ignores_satellite_order(env):
    policy, obs = Policy(), env.reset()
    perm = np.random.default_rng(0).permutation(6)
    f = lambda leo: policy.leo_logits(*policy.encode(torch.as_tensor(leo)[None], torch.as_tensor(obs['ue'])[None],
                                                     torch.as_tensor(obs['glob'])[None]))[0, 1:]
    assert torch.allclose(f(obs['leo'])[torch.as_tensor(perm)], f(obs['leo'][perm]), atol=1e-6)


def test_gae_without_smoothing_is_the_td_error():
    assert np.allclose(gae([1.0, 2.0], np.array([0.5, 1.0, 3.0]), 0.9, 0.0), [1 + 0.9 - 0.5, 2 + 2.7 - 1])
    assert np.allclose(gae([1.0, 2.0], np.zeros(3), 1.0, 1.0), [3, 2])


def test_rules_run(env):
    for act in RULES.values():
        assert np.isfinite(run_episode(env, act)['reward'])
