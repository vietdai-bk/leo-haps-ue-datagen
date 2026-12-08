import numpy as np
import pytest

torch = pytest.importorskip('torch')

from drl.env import N_UE, RULES, Env, run_episode
from drl.off_policy import one_hot
from drl.policies import ALGOS, Policy
from drl.train import gae, main
from leo_haps_ue_datagen.v3 import config
from leo_haps_ue_datagen.v3.build import build
from leo_haps_ue_datagen.v3.context import Context


@pytest.fixture(scope='module')
def env():
    return Env(Context(config.profile('paper_ku', slots=3, satellites=6, ues=12), 5, 'storm')._episode)


@pytest.mark.parametrize('algo', ['am_ppo', 'ppo', 'ppo_mask', 'ar_ppo'])
def test_stored_log_probability_is_reproduced_and_actions_are_allowed(env, algo):
    torch.manual_seed(0)
    policy, obs, rows = Policy(algo), env.reset(), []
    while obs is not None:
        rows.append(policy.act(env, obs))
        if policy.masks:
            assert obs['mask'][rows[-1]['a']] and rows[-1]['uf'].shape == (12, N_UE)
            assert rows[-1]['um'][np.arange(12), rows[-1]['x']].all()
            assert np.array_equal(env.x[env.order], rows[-1]['x'])
        obs, r, info = env.step()
        assert np.isfinite(r) and 0 <= info['qoe'] <= 1 + 1e-9
    b = {k: torch.as_tensor(np.stack([row[k] for row in rows])) for k in rows[0]}
    logp, ent, _ = policy.evaluate(b)
    assert logp.shape == (3, 13) and torch.allclose(logp, b['logp'], atol=1e-4)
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


def test_unmasked_action_to_an_unavailable_leo_gives_no_service(env):
    env.reset()
    down = np.flatnonzero(~env.o['bh_available'])
    env.o = dict(env.o, bh_available=np.zeros_like(env.o['bh_available'])) if not down.size else env.o
    env.apply(int(down[0]) + 1 if down.size else 1, np.ones(12, int))
    assert env.a == 0 and not env.x.any()


def test_handover_penalty(env):
    def second_reward(keep):
        env.reset()
        a = int(np.argmax(env.o['bh_capacity_bps'])) + 1
        env.apply(a, np.ones(12, int))
        env.step()
        prev = env.prev
        env.prev = prev if keep else (0, prev[1] * 0)
        env.apply(a, np.ones(12, int))
        return env.step()[1:]
    (r1, i1), (r0, i0) = second_reward(True), second_reward(False)
    c = env.c
    cost = lambda i: c.lambda_bh_ho * i['bh_handover'] + c.lambda_ue_ho * i['ue_handover']
    assert i1['bh_handover'] == 0 and cost(i0) > cost(i1)
    assert r1 - r0 == pytest.approx(cost(i0) - cost(i1))


def test_one_hot_passes_the_gradient():
    logits = torch.tensor([[0.0, 1.0, 2.0]], requires_grad=True)
    y = one_hot(torch.log_softmax(logits, -1), False)
    assert torch.allclose(y.detach(), torch.tensor([[0.0, 0.0, 1.0]]), atol=1e-6)
    y[0, 2].backward()
    assert logits.grad.abs().sum() > 0


def test_every_algorithm_trains_and_evaluates(tmp_path, capsys):
    c = config.profile('paper_ku', slots=6, satellites=4, ues=8)
    build(c, tmp_path / 'd' / 'batch_00', dict(train=1, validation=1, test=1), runtime=False, log=lambda *_: None)
    common = ['--data', str(tmp_path / 'd'), '--workers', '1']
    for algo in ALGOS:
        main(['train', '--algo', algo, '--out', str(tmp_path / algo), '--iterations', '1', '--fragments', '2', '--steps', '4',
              '--updates', '2', '--epochs', '1', *common])
    main(['train', '--algo', 'am_ppo', '--init-rule', '--out', str(tmp_path / 'init'), '--iterations', '1', '--fragments', '2', '--steps', '4', *common])
    main(['eval', '--models', str(tmp_path / 'init' / 'best.pt'), *common])
    assert 'AM-PPO-SCA + rule init' in capsys.readouterr().out
    main(['eval', '--models', *(str(tmp_path / a / 'best.pt') for a in ALGOS), *common])
    out = capsys.readouterr().out
    assert all(line.startswith(n) for line, n in zip(out.splitlines()[-len(ALGOS):], ALGOS.values()))


@pytest.mark.parametrize('algo', ['am_ppo', 'ppo'])
def test_policy_follows_a_given_action(env, algo):
    obs = env.reset()
    RULES['HAPS-first, max capacity'](env, obs)
    a, x = env.a, env.x.copy()
    row = Policy(algo).act(env, obs, follow=(a, x[env.order]))
    assert env.a == a == row['a'] and np.array_equal(env.x, x) and np.array_equal(row['x'], x[env.order])
