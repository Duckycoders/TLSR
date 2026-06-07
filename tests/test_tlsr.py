"""Tests for TLSR library."""
import math
from tlsr import TLSREngine, TLSRConfig, Turn, CachedTrajectory
from tlsr.cache import TrajectoryCache
from tlsr.verifier import TurnVerifier, VerifierConfig, Verdict


def test_cache_basic():
    cache = TrajectoryCache(max_entries=5)
    traj = CachedTrajectory(prompt_ids=[1,2,3], turns=[], reward=1.0, epoch=0)
    cache.put([1,2,3], traj)
    assert cache.get([1,2,3]) is not None
    assert cache.get([4,5,6]) is None
    assert len(cache) == 1


def test_cache_eviction():
    cache = TrajectoryCache(max_entries=3)
    for i in range(5):
        cache.put([i], CachedTrajectory([i], [], 0, 0))
    assert len(cache) == 3
    assert cache.get([0]) is None  # evicted
    assert cache.get([4]) is not None  # recent


def test_verifier_accept():
    v = TurnVerifier(VerifierConfig(lenience=1.2, min_ratio=0.5, max_ratio=2.5))
    turn = Turn(0, [10,11,12], [-1.0, -1.0, -1.0], [20,21])
    cached = CachedTrajectory([1,2,3], [turn], 1.0, 0)

    def score_fn(ctx, ids):
        return [-1.01, -0.99, -1.0]  # very close to old

    result = v.verify(cached, score_fn)
    assert result.first_rejection == 1
    assert result.verdicts[0] == Verdict.ACCEPTED


def test_verifier_reject():
    v = TurnVerifier(VerifierConfig(lenience=1.0, min_ratio=0.5, max_ratio=2.5))
    turn = Turn(0, [10,11,12], [-1.0, -1.0, -1.0], [20,21])
    cached = CachedTrajectory([1,2,3], [turn], 1.0, 0)

    def score_fn(ctx, ids):
        return [-5.0, -5.0, -5.0]  # very different

    result = v.verify(cached, score_fn)
    assert result.first_rejection == 0
    assert result.verdicts[0] == Verdict.REJECTED


def test_verifier_cascade_reject():
    v = TurnVerifier(VerifierConfig(lenience=1.0))
    turns = [
        Turn(0, [10], [-1.0], [20]),
        Turn(1, [11], [-1.0], [21]),
        Turn(2, [12], [-1.0], [22]),
    ]
    cached = CachedTrajectory([1], turns, 1.0, 0)

    call_count = [0]
    def score_fn(ctx, ids):
        call_count[0] += 1
        if call_count[0] <= 2:
            return [-1.01]  # accept first two
        return [-5.0]  # reject third

    result = v.verify(cached, score_fn)
    assert result.first_rejection == 2
    assert len(result.accepted_turns) == 2


def test_engine_fresh_rollout():
    engine = TLSREngine(TLSRConfig(enabled=True))

    gen_calls = [0]
    def gen_fn(ctx):
        gen_calls[0] += 1
        if gen_calls[0] > 3:
            return {"done": True, "token_ids": [], "log_probs": [], "text": ""}
        return {"token_ids": [100+gen_calls[0]], "log_probs": [-1.0], "text": "action", "done": False}

    def env_fn(text):
        return {"token_ids": [200], "done": gen_calls[0] >= 3, "reward": 1.0, "tool_type": "bash"}

    def score_fn(ctx, ids):
        return [-1.0] * len(ids)

    result = engine.rollout([1,2,3], score_fn, gen_fn, env_fn, max_turns=5)
    assert len(result["turns"]) == 3
    assert result["tlsr_accepted"] == 0  # first time, no cache


def test_engine_second_epoch_reuse():
    engine = TLSREngine(TLSRConfig(lenience=1.5))

    gen_calls = [0]
    def gen_fn(ctx):
        gen_calls[0] += 1
        if gen_calls[0] > 3:
            return {"done": True, "token_ids": [], "log_probs": [], "text": ""}
        return {"token_ids": [100+gen_calls[0]], "log_probs": [-1.0], "text": "act", "done": False}

    def env_fn(text):
        return {"token_ids": [200], "done": gen_calls[0] >= 3, "reward": 1.0, "tool_type": "bash"}

    def score_fn(ctx, ids):
        return [-1.01] * len(ids)  # very close → accept

    # Epoch 0: fresh
    r1 = engine.rollout([1,2,3], score_fn, gen_fn, env_fn, epoch=0)
    assert r1["tlsr_accepted"] == 0

    # Reset gen counter
    gen_calls[0] = 0

    # Epoch 1: should reuse from cache
    r2 = engine.rollout([1,2,3], score_fn, gen_fn, env_fn, epoch=1)
    assert r2["tlsr_accepted"] > 0  # some turns reused!
    assert engine.stats.accept_rate > 0


def test_auto_disable():
    engine = TLSREngine(TLSRConfig(auto_disable_after=3))

    def gen_fn(ctx):
        return {"token_ids": [100], "log_probs": [-1.0], "text": "x", "done": False}
    def env_fn(text):
        return {"token_ids": [200], "done": True, "reward": 0.0, "tool_type": "bash"}
    def score_fn_reject(ctx, ids):
        return [-10.0] * len(ids)  # always reject

    # Populate cache
    engine.rollout([1], score_fn_reject, gen_fn, env_fn, epoch=0)

    # 3 consecutive all-rejects should disable
    for i in range(4):
        engine.rollout([1], score_fn_reject, gen_fn, env_fn, epoch=i+1)

    assert not engine._active  # auto-disabled


if __name__ == "__main__":
    test_cache_basic()
    test_cache_eviction()
    test_verifier_accept()
    test_verifier_reject()
    test_verifier_cascade_reject()
    test_engine_fresh_rollout()
    test_engine_second_epoch_reuse()
    test_auto_disable()
    print("All 8 tests passed!")
