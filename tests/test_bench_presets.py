# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Named decoder settings (--preset) of pelagos.bench.throughput. No GPU is needed."""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")
pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")

from pelagos.bench import throughput as tp  # noqa: E402
from pelagos.decoder import RelayBPDecoder  # noqa: E402


def test_presets_use_decoder_arguments() -> None:
    params = set(inspect.signature(RelayBPDecoder.__init__).parameters)
    for name, kw in tp.PRESETS.items():
        assert set(kw) <= params, (name, set(kw) - params)
    assert tp.PRESETS["default"] == tp.RELAY_DEFAULTS


@pytest.mark.parametrize(
    ("name", "interval"), [("paper-144", (-0.24, 0.66)), ("paper-288", (-0.161, 0.815))]
)
def test_paper_presets_match_table_i(name: str, interval: tuple) -> None:
    kw = tp.PRESETS[name]
    assert kw["pre_iter"] == 80 and kw["num_sets"] == 50 and kw["set_max_iter"] == 60
    assert kw["stop_nconv"] == 1 and kw["gamma0"] == 0.125 and kw["seed"] == 0
    assert kw["data_type"] == "float32" and kw["gamma_dist_interval"] == interval


def test_cli_applies_preset_then_relay_kwargs(monkeypatch, tmp_path) -> None:
    seen = {}

    def fake_run(w, spec, **kw):
        seen["relay_kwargs"] = spec.relay_kwargs
        return SimpleNamespace()

    monkeypatch.setattr(tp, "load_workload", lambda name, path: object())
    monkeypatch.setattr(tp, "run_benchmark", fake_run)
    monkeypatch.setattr(tp.dataclasses, "asdict", lambda r: {"shots_per_s": 1.0})
    out = tmp_path / "r.jsonl"
    tp.main([
        "--circuit", "c.stim", "--name", "w", "--B", "8", "--n-batches", "1", "--out", str(out),
        "--preset", "paper-144", "--relay-kwargs", '{"stop_nconv": 2}',
    ])  # fmt: skip
    assert seen["relay_kwargs"] == {**tp.PRESETS["paper-144"], "stop_nconv": 2}
    row = json.loads(out.read_text().strip())
    assert row["preset"] == "paper-144" and row["relay_kwargs"]["stop_nconv"] == 2
