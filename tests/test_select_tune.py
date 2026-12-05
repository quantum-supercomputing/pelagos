# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""check_and_select_kernel is tuned on a check_ok input in which every 64th lane has converged.

Tuning on the live check_ok, where no lane has converged yet, never times the weight pass
over the variables, so the chosen config varied between tune caches.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")
from scipy.sparse import csr_matrix  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available (Triton requires a GPU)"
)


def _decoder(perf: str):  # noqa: ANN202
    from pelagos.decoder import RelayBPDecoder

    rng = np.random.default_rng(7)
    H = np.zeros((60, 180), dtype=np.uint8)
    for v in range(180):
        H[rng.choice(60, 6, replace=False), v] = 1
    return csr_matrix(H), RelayBPDecoder(
        H_csr=csr_matrix(H), error_priors=np.full(180, 0.04), pre_iter=5, num_sets=2,
        set_max_iter=5, stop_nconv=2, algo="relay", perf=perf, seed=3,
    )  # fmt: skip


@pytest.mark.parametrize("perf", ["throughput", "default"])
def test_select_tuned_on_converged_lanes(monkeypatch: pytest.MonkeyPatch, perf: str) -> None:
    """The select benchmark sees check_ok = 1 on rows b % 64 == 0 and 0 elsewhere, under a
    cache key marked "bench": "conv64"; the live check_ok is not that tensor."""
    import pelagos.autotune as ac

    seen: list = []

    def bench(*, kernel, args, configs, **kw):  # noqa: ANN001, ANN003, ANN202
        if kernel.__name__ == "check_and_select_kernel":
            seen.append(args[0].clone())
        return configs[0]

    keys: list = []
    monkeypatch.setattr(ac, "try_get_saved", lambda name, key: None)
    monkeypatch.setattr(
        ac, "set_saved", lambda name, key, meta: keys.append(key) if "select" in name else None
    )
    monkeypatch.setattr(ac, "bench_and_select", bench)
    H, dec = _decoder(perf)
    B = 130
    e = (np.random.default_rng(1).random((B, H.shape[1])) < 0.04).astype(np.uint8)
    dec.decode(torch.from_numpy(((H @ e.T) % 2).T.astype(np.uint8)).cuda())

    assert seen, "check_and_select_kernel was not tuned"
    ok = seen[0]
    assert ok.shape == (B, H.shape[0])
    rows = torch.arange(B, device=ok.device) % 64 == 0
    assert bool((ok[rows] == 1).all()) and bool((ok[~rows] == 0).all())
    assert keys and all(k.get("bench") == "conv64" for k in keys)
