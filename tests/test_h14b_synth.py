"""H14-B synthetic generator: label jitter option."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.quant.h14b_synth import rounded_box


def test_zero_jitter_is_plain_round_and_draws_nothing():
    rng = np.random.default_rng(0)
    state = rng.bit_generator.state
    assert rounded_box((10.3, 20.6, 14.4, 25.5), rng, 0.0) == (10, 21, 14, 26)
    assert rng.bit_generator.state == state          # no random numbers consumed -> B1/B2 data unchanged


def test_jitter_moves_labels_off_round_at_expected_rate():
    rng = np.random.default_rng(0)
    box = (10.0, 20.0, 15.0, 26.0)                    # integer edges: round() keeps them
    n, changed = 4000, 0
    for _ in range(n):
        changed += sum(a != b for a, b in zip(rounded_box(box, rng, 0.5), box))
    frac = changed / (4 * n)
    # P(|N(0, 0.5)| >= 0.5) = 2 * (1 - Phi(1)) = 0.3173
    assert abs(frac - 0.3173) < 0.02, frac


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
