# Third-party source

The main project is licensed under Apache-2.0. Bundled components retain their
own license terms and attribution; the project license does not replace them.

| Component | Location | License | Provenance |
| --- | --- | --- | --- |
| EverAlgo-derived native algorithms | `opendde_harness/memory_engine/protea` | Apache-2.0 | [LICENSE](LICENSE) |
| protea-mv2 / Memvid fork | `opendde_harness/memory_engine/protea/storage/mv2_native` | Apache-2.0 | [LICENSE](storage/mv2_native/LICENSE), [modifications](storage/mv2_native/NOTICE) |
| HNSW patch used by protea-mv2 | `opendde_harness/memory_engine/protea/storage/mv2_native/third_party/hnsw` | MIT | [LICENSE](storage/mv2_native/third_party/hnsw/LICENSE), [patch description](storage/mv2_native/NOTICE) |

Other Python and Rust dependencies are resolved through `uv.lock` and the native
fork's `Cargo.lock`; they are not relicensed by this repository. Model weights,
Foldseek and MMseqs2 executables are not bundled. Review their licenses when
provisioning or distributing a deployment.

Changes to upstream-derived algorithms must retain upstream hashes, update fork hashes,
record the modification in the component notice, and pass its affected tests.
