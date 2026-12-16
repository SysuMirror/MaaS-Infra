# Concurrent decode optimization — stage data (2026-12-16)

Goal: improve concurrent decode speed observed on `/infra` Test page, recording each stage's data.
All measurements are in zero-traffic windows against the local engine (:8093), temperature 0.1,
unique salted prompts, thinking off. `STAGES.md` has the narrative + rejected experiments;
`metrics.csv` is the tidy table for plotting; `raw/` holds the original JSON with engine log slices;
`deployed_profile_changes.json` lists only the profile fields changed from the baseline (no secrets).

Main result (deployed 2026-12-16 00:15 CST, engine binary unchanged `qwen4-opt-kvpreempt-20261215`):
- short 160-token concurrent prompts: n=8 359.9 → 551.0 agg tok/s (+53%), per-request 57.2 → 90.4 tok/s;
  n=4 223.9 → 397.3 (+77%).
- steady 512-token decode: n=8 437.3 → 753.4 agg tok/s (+72%), per-request 59.9 → 103.4 tok/s;
  n=4 241.4 → 491.5 (+104%), n=6 348.3 → 636.4 (+83%).
- solo n=1 ~200 tok/s unchanged; 32K needle TTFT 2.86 s PASS; verify_contract 20/20; golden 5/6 rule, 4/6 exact baseline parity.

Config diff: `--batch-groups 4→2`, `--layer-split 19→22`, `--kv-resident auto(20520)→8192`,
`STRATA_PIPED_DF2 1→0`, `STRATA_BATCH_SELF_COMMIT 0→1` (batch 8 unchanged).


Stage 9 (deployed 2026-12-16 01:28 CST, config-only): prefill chunk `1024 -> 6144`.
4 x ~29.8K unique prompts: wall 13.048 -> 10.868 s (-17%), per-request prefill 10.1-10.9k -> 12.7-13.2k tok/s
(production validation 11.263 s wall, 12.1-13.4k tok/s). 3K prompt 439 -> 365 ms. Expert cache stays 100% resident;
free VRAM after load 1652 / 3320 MiB. Golden 5/6 rule / 4/6 exact, verify_contract 20/20, production longout512
n=8 740.5 agg / 102.0 per-req, n=4 444.8 / 134.0. Layer-major prefill was tried and rejected (21.36 s wall).
See STAGES.md Stage 9 and raw/lm_test_ck*.json, raw/prod_ck6144_n4_30k.json, raw/stage9_*.json.


Stage 10 (deployed 2026-12-16 01:47 CST): release `qwen4-opt-decouple-20261216` (sha 8817319e..., git 224b08a1c;
rollback `qwen4-opt-kvpreempt-20261215` sha 9c867f2b). DEC-3 module extractions + 34 serve module libs + 42
whole-archive smoke binaries + `--prefill 6144`. Verified golden 5/6 rule / 4/6 exact, verify_contract 20/20,
4x29.8K wall 10.806 s, longout512 n=4 476.3/137.4 and n=8 731.9/99.9 agg/per-req (noise vs prior release).
See STAGES.md Stage 10, raw/devbin_*.json, raw/stage10_*.json, release_qwen4-opt-decouple-20261216_*.json.
