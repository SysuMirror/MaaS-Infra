# SSE fork: two-GPU serving, batch chains, and a RAG entry proxy

This branch is the Strata engine as deployed on the SSE box (2x RTX 4090 D, 48 GB of VRAM, 216 GB RAM, Linux),
plus the changes that deployment needed.  Everything here is measured on that box with
Qwen3.8-Flash-Next IQ3_XXS, greedy, `--reasoning-effort none`, 192-256-token answers.

## 1. Two-GPU layer split

`--layer-split 24 --trim-stage-weights --batch 4 --batch-groups 2 --pool-workers 24`, one GPU per half of the
layers.  Versus the single-GPU deployment, the expert cache went from 42% to 84% of the routed experts resident
and the batch windows are pipelined across the two stages.

## 2. Batch chains (`--batch-mtp`)

`chain_step()` in `src/program/generate.cpp` + `MtpDrafter::draft_batch()` in `src/core/mtp.cpp`.

* A batch window holds `S x L` rows: every active slot carries its held token plus up to `L-1` MTP drafts
  (`L = min(--spec-ish chain rows, kVerifyMaxT / S)`), one window verifies them together.
* The drafter is **batched over the slots**: one captured graph per `(S, L)` runs the whole group's chain
  (catch-up K/V, one full row a slot, the chain steps) in single launches instead of one launch and one host
  round trip a slot.  Zero kernel changes: `record_forward` takes a per-row slot map (`row_slots_`), the way the
  verifier's batch windows already address their rows.
* Slots that cannot chain (sampled requests, `L < 2`, or a capture that failed) keep the **pipelined one-token
  windows**.  A chain window or draft that fails is reported and turns chains off for the rest of the process -
  it never takes the engine down.

Measured, aggregate tokens/s over 1/2/4/8 concurrent requests (`bench/runs/conc-p2-*` on the box):

| concurrency | base | batch chains |
| ---: | ---: | ---: |
| 1 | 96.5 | **106.1** |
| 2 | 77.0 | **94.1** |
| 4 | 118.1 | **148.9** |
| 8 | 131.3 | **153.3** |

Correctness: `tools/batch_test.py` and `tools/batch_chain_live_test.py --phases 1,2,3,4`, exact mode
(`--pcie-frac 0 --adapt-every 1000000`): every greedy slot's tokens are IDENTICAL to its solo run.  Sampled
requests are not token-identical between the solo and the batch path (each draws its own Philox stream) - that
is true of the base engine too, and the outputs are valid samples either way.

## 3. RAG entry proxy (`sse-deploy/rag-proxy/`)

The one externally reachable port is 8080, served by a small HTTP proxy; the engine itself listens on loopback
8090.  The proxy passes short conversations through byte-for-byte, and when a conversation outgrows the 262144
model window it replaces the older history with retrieved excerpts (bge-m3 embeddings + bge-reranker-v2-m3 on
the intranet) assembled to fit the window.  Retrieval state is in memory only, assembled blocks are kept stable
across turns (the engine's prefix cache is what makes a 250K-token turn answer in seconds instead of a minute).

Measured: pass-through is token-identical to the direct engine; a 280-turn / 287K-token conversation assembles,
recalls a fact from turn 1, and answers in 13 s.  Two relay bugs found and fixed on the way, both cost more than
any model setting: `read(8192)` on a chunked SSE response waits for 8 KB before forwarding (adds ~300 ms to every
streamed reply; `read1()` fixes it), and counting a request's tokens before forwarding evicts that conversation's
prefix state from the engine (0.1 s -> 0.4 s TTFT; short requests now skip the count).

## 4. Reproduce

```
sse-deploy/run-iq3_xxs.sh          # engine + API server on loopback 8090 (config in strata-<model>.json)
sse-deploy/rag-proxy/README.md     # the proxy: config, tests, health
bench/single_ab.py                 # direct vs proxy: TTFT and tokens/s
tools/batch_test.py --exe <engine> --config <cfg> --batch 4 --n 4 --max-new 64
```
