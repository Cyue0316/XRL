# Upstream provenance

- Repository: https://github.com/mll-lab-nu/RAGEN
- Branch: `main`
- Commit: `d97bb3284e99568adfd44ee15c736d7685c07512`
- `verl` submodule commit: `d62da4950573d7a4b7ef2362337952e7ab59e78d`
  (`verl 0.6.1`)
- Retrieved: 2026-08-24

This directory is an unmodified source snapshot, except for the XRL integration
configs named `config/xrl_*`. The `verl` submodule is also an archive snapshot
without nested Git metadata. The XRL launcher puts this pinned runtime before
the repository-root `verl 0.4.0.dev`, preventing the two incompatible APIs from
being mixed.
