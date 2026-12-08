"""Regression tests for legacy Qiskit Pulse feature registration."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("qiskit.pulse")

from qiskit.circuit import Parameter
from qiskit_qm_provider.pulse.quam_qiskit_pulse import register_pulse_features


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("numeric_last", [False, True])
def test_register_pulse_features_binds_each_expression(reverse, numeric_last):
    theta = Parameter("theta")
    phi = Parameter("phi")
    expressions = {"amp": 2 * theta, "angle": theta + phi}
    items = list(expressions.items())
    if reverse:
        items.reverse()
    if numeric_last:
        items.append(("sigma", 16))
    pulse = SimpleNamespace(parameters=dict(items))
    values = {"theta": 0.1, "phi": 0.3}

    # Isolate registration from the QUA expression lowering implementation.
    with patch(
        "qiskit_qm_provider.pulse.quam_qiskit_pulse.sympy_to_qua",
        side_effect=lambda expr, val: (expr, val),
    ):
        registered = register_pulse_features(pulse)
        assert set(registered) == set(expressions)
        for name, expression in expressions.items():
            assert registered[name](values) == (expression.sympify(), values)
