# the gabbro-passive python package.
#
# Written by Aaron Girard, Center for Wave Phenomena,
# Colorado School of Mines, September 2026.
# Updated October 2026.
#
# Copyright 2026 The gabbro authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 The gabbro authors
# Provenance: original work.
'''
The python side of gabbro-passive, the sibling that holds the
passive-seismic suite's device-capable tools (ADR 0014, ADR 0015).

The package is a stub: it carries the version and nothing else. The
tools are C and CUDA programs, built by make against a core checkout
at the pin meta/CORE_PIN names, and the flow engine finds them on
PATH: xcorr, the ambient-noise correlator (cpu and cuda backends);
hvsr, the multitaper H/V spectral ratio (cpu and cuda); and
ellipticity, Rayleigh-wave H/V from xcorr's rotated blocks (cpu).
The CPU passive tools of the QC chain live in the core package.
'''

__version__ = '0.0.1.dev0'
