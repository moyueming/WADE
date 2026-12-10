import numpy as np
import pytest

from kreda.contracts import EDAAction, Operator
from kreda.envs.galaxy_env import GalaxyEDAEnv


def test_evidence_retains_predicates_and_real_distributions(store):
    from kreda.rl.environment import EvidenceEnv

    env = EvidenceEnv(
        GalaxyEDAEnv(store, max_steps=3, allow_stop=False), context="Compare redshift distributions"
    )
    old = GalaxyEDAEnv(store, max_steps=3, allow_stop=False)
    obs, _ = env.reset(seed=4)
    expected, _ = old.reset(seed=4)
    assert np.array_equal(obs, expected)
    action = env.unwrapped.action_catalog.encode(
        EDAAction(candidate_index=0, operator=Operator.FACET, column="u")
    )
    obs, _, _, _, info = env.step(action)
    expected, _, _, _, _ = old.step(action)
    assert np.array_equal(obs, expected)
    step = info["evidence"]
    assert step.source.row_count == len(store._frame)
    assert step.results[0].predicates[0][0] == "u"
    candidate = env.unwrapped.candidates[0]
    summary = step.results[0].statistics["redshift"]
    values = store._frame.loc[candidate.row_indices, "redshift"].dropna()
    assert summary.mean == pytest.approx(values.mean())
    assert sum(summary.bin_counts) == len(values)
    assert step.results[0].reference_id == step.source.region_id
    assert step.results[0].overlap_source == pytest.approx(candidate.row_count / len(store._frame))


def test_replay_rejects_incompatible_results(store):
    from kreda.rl.data import enrich_legacy
    from kreda.sessions.rollout import RandomMaskedPolicy, generate_session

    env = GalaxyEDAEnv(store, max_steps=3, allow_stop=False)
    session = generate_session(env, RandomMaskedPolicy(3), seed=3, deterministic=False)
    result = enrich_legacy(store, session, context="Compare populations", dataset_id="test")
    assert len(result.steps) == 3
    session.steps[0].result.row_counts[0] += 1
    with pytest.raises(ValueError, match="replay"):
        enrich_legacy(store, session, context="Compare populations", dataset_id="test")


def test_checkpoint_bin_edges_are_validated(store):
    from kreda.rl.policy import validate_source_data

    with pytest.raises(ValueError, match="bin"):
        validate_source_data({"bin_edge_hash": "wrong"}, store, "fixture")


def test_fixed_horizon_is_terminal_to_prevent_ppo_value_bootstrap(store):
    from stable_baselines3.common.vec_env import DummyVecEnv

    from kreda.rl.environment import EvidenceEnv

    vector = DummyVecEnv(
        [
            lambda: EvidenceEnv(
                GalaxyEDAEnv(store, max_steps=2, allow_stop=False), context="Compare populations"
            )
        ]
    )
    vector.reset()
    for _ in range(2):
        action = int(np.flatnonzero(vector.envs[0].action_masks())[0])
        _, _, done, infos = vector.step([action])
    assert done[0]
    assert not infos[0]["TimeLimit.truncated"]
    vector.close()
