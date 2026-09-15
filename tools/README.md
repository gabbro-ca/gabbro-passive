# Tools

One directory per tool, each with a `tool.toml`, the same registry
pattern as the core (core PLAN.md sect. 5.1): the toml is the single
source of truth and the core's `scripts/codegen.py` generates the
rest. A device-capable tool declares its `[device]` table per the
core's `docs/design/gpu-device-story.md`, keeps one shared numerical
core with a cpu backend as the reference, and gates cpu/gpu
agreement in ci.

Empty at the scaffold. The first tool is the ambient-noise
correlator; its spec lands before its code.
