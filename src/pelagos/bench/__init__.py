# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Benchmark and equivalence tooling for the Triton relay-BP decoder.

- ``pelagos.bench.workloads``: check matrices, shot sampling and logical-failure counts
  for a stim circuit.
- ``pelagos.bench.throughput``: timed decoding runs (shots/s, iterations, LER), with a
  command line (``python -m pelagos.bench.throughput``).
- ``pelagos.bench.kernel_bench``: median c2v and v2c kernel times at a chosen number of
  active lanes (``python -m pelagos.bench.kernel_bench``).
- ``pelagos.bench.equivalence``: per-shot bit-identity check and paired statistical
  comparison of two decoders on the same shots.

The submodules need the ``stim`` and ``bench`` extras.
"""
