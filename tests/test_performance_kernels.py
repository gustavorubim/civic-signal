"""Check parity between accelerated and reference binary simulation kernels."""

from __future__ import annotations

import numpy as np

from civic_signal.performance.kernels import binary_draw_kernel, simulate_binary_draw_arrays


def test_binary_draw_kernel_matches_reference_at_clipping_and_ties() -> None:
    first_shares = np.array([0.1, 0.9])
    turnout_bases = np.array([1000, 2000])
    national_errors = np.array([-0.2, 0.2, 0.0])
    local_errors = np.array([[0.0, 0.0, 0.4], [0.0, 0.0, -0.4]])
    party_signs = np.array([1.0, -1.0])
    turnout_multipliers = np.array([1.0, 0.9, 1.1])
    inputs = (first_shares, turnout_bases, national_errors, local_errors)

    reference = simulate_binary_draw_arrays(
        *inputs,
        use_numba=False,
        party_signs=party_signs,
        turnout_multipliers=turnout_multipliers,
    )
    # Exercise the undecorated implementation as well as the compiled dispatcher.
    # This verifies that JIT acceleration preserves the same numerical contract.
    uncompiled = getattr(binary_draw_kernel, "py_func", binary_draw_kernel)
    kernel_result = uncompiled(*inputs, party_signs, turnout_multipliers)
    accelerated = simulate_binary_draw_arrays(
        *inputs,
        use_numba=True,
        party_signs=party_signs,
        turnout_multipliers=turnout_multipliers,
    )

    draw_ids, correlated_ids, race_indices, options, turnouts, shares, winners = reference
    np.testing.assert_array_equal(draw_ids, np.tile(np.repeat(np.arange(3), 2), 2))
    np.testing.assert_array_equal(correlated_ids, draw_ids)
    np.testing.assert_array_equal(race_indices, np.repeat([0, 1], 6))
    np.testing.assert_array_equal(options, np.tile([0, 1], 6))
    np.testing.assert_array_equal(turnouts, np.repeat([1000, 900, 1100, 2000, 1800, 2200], 2))
    np.testing.assert_allclose(shares[::2], [0.02, 0.3, 0.5, 0.98, 0.7, 0.5])
    np.testing.assert_allclose(shares[::2] + shares[1::2], 1.0)
    np.testing.assert_array_equal(winners[::2], [False, False, True, True, True, True])
    np.testing.assert_array_equal(winners[1::2], ~winners[::2])

    for candidate in (kernel_result, accelerated):
        for expected, actual in zip(reference, candidate, strict=True):
            np.testing.assert_allclose(actual, expected)
