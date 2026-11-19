"""Checklist step 7 (fake batch): advantages of the ported estimators on rewards (+1, 0, -1).

  NSR-Abstain          (psr_nsr, advantage=negative)            -> (0,   0, -1)
  W-REINFORCE-Abstain  (psr_nsr, advantage=weighted, alpha=0.1) -> (0.1, 0, -1)
  PSR                  (psr_nsr, advantage=positive)            -> (1,   0,  0)
  GRPO                 (verl built-in)                           -> group-normalized

Needs the patched verl installed (cluster env):  python tests/test_advantage.py   (or pytest)
"""

import os

import numpy as np
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.metric_utils import compute_group_outcome_metrics, compute_reward_extra_metrics
from verl.trainer.ppo.ray_trainer import AdvantageEstimator, compute_advantage

RESP_LEN = 6
LENGTHS = [3, 6, 1]  # valid response lengths for the three samples
REWARDS = [1.0, 0.0, -1.0]


def fake_batch(rewards=REWARDS, lengths=LENGTHS, uids=None):
    bs = len(rewards)
    mask = torch.zeros(bs, RESP_LEN)
    tlr = torch.zeros(bs, RESP_LEN)
    for i, (r, n) in enumerate(zip(rewards, lengths)):
        mask[i, :n] = 1
        tlr[i, n - 1] = r  # verl puts the outcome reward on the last valid token
    uids = np.array(uids if uids is not None else ["q0"] * bs, dtype=object)
    return tlr, mask, uids


def algo_cfg(**kw):
    """Algorithm config exactly as the trainer sees it: the patched ppo_trainer.yaml + overrides."""
    import verl

    yaml_path = os.path.join(os.path.dirname(verl.__file__), "trainer", "config", "ppo_trainer.yaml")
    algo = OmegaConf.load(yaml_path).algorithm
    for k, v in kw.items():
        algo[k] = v
    return algo


def seq_adv(adv, mask):
    """Every valid token must carry the same advantage; return it per sequence."""
    out = []
    for i in range(adv.shape[0]):
        vals = adv[i][mask[i].bool()]
        assert torch.allclose(vals, vals[0].expand_as(vals)), f"non-constant advantage in row {i}: {vals}"
        assert torch.all(adv[i][~mask[i].bool()] == 0), f"advantage leaks onto padding in row {i}"
        out.append(round(vals[0].item(), 6))
    return out


def test_yaml_defaults():
    algo = algo_cfg()
    assert algo.advantage == "negative" and abs(algo.positive_advantage_weight - 0.1) < 1e-12
    assert core_algos.get_adv_estimator_fn("psr_nsr") is core_algos.compute_psr_nsr_outcome_advantage
    assert AdvantageEstimator.PSR_NSR == "psr_nsr"


def test_psr_nsr_modes():
    tlr, mask, _ = fake_batch()
    expected = {
        ("negative", 0.1): [0.0, 0.0, -1.0],
        ("weighted", 0.1): [0.1, 0.0, -1.0],
        ("weighted", 0.05): [0.05, 0.0, -1.0],
        ("weighted", 0.25): [0.25, 0.0, -1.0],
        ("weighted", 0.0): [0.0, 0.0, -1.0],  # alpha = 0 reduces to NSR
        ("weighted", 1.0): [1.0, 0.0, -1.0],  # alpha = 1 is plain REINFORCE on the ternary reward
        ("positive", 0.1): [1.0, 0.0, 0.0],
    }
    for (mode, alpha), exp in expected.items():
        adv, ret = core_algos.compute_psr_nsr_outcome_advantage(
            token_level_rewards=tlr, response_mask=mask, config=algo_cfg(advantage=mode, positive_advantage_weight=alpha)
        )
        got = seq_adv(adv, mask)
        assert got == exp, f"{mode} alpha={alpha}: got {got}, expected {exp}"
        assert seq_adv(ret, mask) == REWARDS


def test_abstain_is_not_penalized():
    # the bug the proposal warns about: keying on "not correct" would give abstentions -1
    tlr, mask, _ = fake_batch(rewards=[0.0, 0.0, 0.0])
    adv, _ = core_algos.compute_psr_nsr_outcome_advantage(tlr, mask, config=algo_cfg(advantage="negative"))
    assert seq_adv(adv, mask) == [0.0, 0.0, 0.0]


def test_dispatch_through_compute_advantage():
    """Same path the trainer uses (ray_trainer.compute_advantage), for all three methods."""
    tlr, mask, uids = fake_batch(rewards=[1.0, 0.0, -1.0, -1.0], lengths=[3, 6, 1, 2], uids=["a", "a", "a", "a"])
    cases = [
        ("psr_nsr", dict(advantage="negative"), [0.0, 0.0, -1.0, -1.0]),
        ("psr_nsr", dict(advantage="weighted", positive_advantage_weight=0.1), [0.1, 0.0, -1.0, -1.0]),
    ]
    for est, kw, exp in cases:
        data = DataProto.from_dict(tensors={"token_level_rewards": tlr.clone(), "response_mask": mask.clone()},
                                   non_tensors={"uid": uids})
        data = compute_advantage(data, adv_estimator=est, num_repeat=4, config=algo_cfg(adv_estimator=est, **kw))
        assert seq_adv(data.batch["advantages"], mask) == exp, (est, kw)

    # GRPO: (r - mean) / (std + eps) within the group, unbiased std as in verl
    data = DataProto.from_dict(tensors={"token_level_rewards": tlr.clone(), "response_mask": mask.clone()},
                               non_tensors={"uid": uids})
    data = compute_advantage(data, adv_estimator=AdvantageEstimator.GRPO, num_repeat=4, config=algo_cfg(adv_estimator="grpo"))
    r = torch.tensor([1.0, 0.0, -1.0, -1.0])
    exp = ((r - r.mean()) / (r.std() + 1e-6)).tolist()
    got = seq_adv(data.batch["advantages"], mask)
    assert np.allclose(got, exp, atol=1e-5), (got, exp)


def test_grpo_all_wrong_group_has_zero_advantage_but_nsr_does_not():
    tlr, mask, uids = fake_batch(rewards=[-1.0, -1.0, -1.0], uids=["b", "b", "b"])
    g, _ = core_algos.compute_grpo_outcome_advantage(tlr, mask, uids)
    n, _ = core_algos.compute_psr_nsr_outcome_advantage(tlr, mask, config=algo_cfg(advantage="negative"))
    assert seq_adv(g, mask) == [0.0, 0.0, 0.0]
    assert seq_adv(n, mask) == [-1.0, -1.0, -1.0]


def test_metrics():
    m = compute_group_outcome_metrics(
        scores=np.array([1, 1, -1, -1, 0, 0, 1, 0]), uids=np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    )
    assert m["group_outcome/all_correct_frac"] == 0.25
    assert m["group_outcome/all_wrong_frac"] == 0.25
    assert m["group_outcome/all_abstain_frac"] == 0.25
    assert m["group_outcome/any_correct_frac"] == 0.5
    assert m["group_outcome/zero_variance_frac"] == 0.75
    e = compute_reward_extra_metrics({"score": [1, 0], "correct": [1.0, 0.0], "label": ["correct", "abstain"]})
    assert e == {"critic/rewards/correct": 0.5}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("all advantage checks passed")
