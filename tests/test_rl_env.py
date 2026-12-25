import numpy as np

from src.rl.dqn import A_FAIL, A_PASS, A_REFER, K, MAIN, Env


class FakeData:
    def __init__(self):
        self.y = np.array([1, 0])
        self.S = np.zeros((2, K), np.float32); self.S[0, 7] = 0.95      # defect visible only in tile 7
        self.sal = np.zeros((2, K), np.float32)
        self.tau = 0.5


def test_rewards_masking_and_no_label_leak():
    env = Env(FakeData(), MAIN)
    o0 = env.reset(0); o1 = env.reset(1)
    assert np.array_equal(o0, o1), "observation before any reveal must not depend on the label"
    env.reset(0)
    _, r, done, _ = env.step(3); assert r == -1 and not done and not env.valid()[3]
    _, r, done, _ = env.step(7); assert env.p() == np.float32(0.95)
    _, r, done, dec = env.step(A_FAIL); assert done and dec == "FAIL" and r == 10
    env.reset(0); _, r, _, _ = env.step(A_PASS); assert r == -100          # false accept
    env.reset(1); _, r, _, _ = env.step(A_FAIL); assert r == -20           # false reject
    env.reset(1); _, r, _, _ = env.step(A_REFER); assert r == -5


def test_budget_exhaustion_fallback():
    env = Env(FakeData(), MAIN)
    env.reset(0); total = 0
    for t in range(K):
        _, r, done, dec = env.step(t); total += r
    assert done and dec == "FAIL" and total == -K + 10                       # fallback: p=0.95 >= tau -> FAIL
