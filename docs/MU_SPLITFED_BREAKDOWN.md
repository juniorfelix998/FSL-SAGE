# MU-SplitFed: paper vs port (changed after review)

**Sources:**
- **Paper:** Liang et al., NeurIPS 2025, arXiv:2510.21155.
- **Authors' code** (Johnny-Zip/MU-SplitFed):
  - LLM/OPT-only and single-client, with no aggregation;
  - does not run as published: it imports a `cezo_fl` package that isn't in
    the repository.
- **The vision baseline here** is the third-party ResNet-18 reimplementation
  in HKU-WILL-Lab/HO-SFL (`mu_splitfed_runner.py`), checked step by step
  against the paper. The commit ported from wasn't recorded; upstream HEAD
  at the 2026-12-22 audit is `862648ccdc2a84119b4fbd67d4fa3ab0d0c43db6`.
- **Label:** report it as a third-party port (a reimplementation). Every change is also listed at
  the top of `src/algos/mu_splitfed.py`.

## Adapting the LLM paper to vision
MU-SplitFed uses no LoRA and no LLM-specific loss: it is full-parameter
zeroth-order training (MeZO-style). So it maps directly onto the benchmark's
ResNet-18 split:
- client = conv1 to layer2, server = layer3 to fc (the same middle cut as every
  method);
- cross-entropy loss;
- the cut activation takes the place of the LLM hidden state.

## The paper, step by step, and where it is in the code

| Paper | What happens | Code (`group_step`) | Charged as |
|---|---|---|---|
| p.4 "a subset of clients", p.8 "10 clients … 50% partial" | benchmark: all 10 clients per step (`sampled_clients: 10`); the paper's 5 of 10 is the optional cell | `_run_grouped_round` in `src/algos/__init__.py` | – |
| Alg.1 L3 | each sampled client pulls the global x_c; the server starts its copy from x_s | pull | `weights.client_down` |
| Eq.4, Alg.1 L5 | client: clean h, h⁺, h⁻ (forward only), sent with the labels | forwards | `cut.act_up` × 3, `cut.labels_up` |
| Eq.5, Alg.1 L6-8 | τ = 2 server steps on that client's copy, on the clean h | server steps | – |
| Eq.6, Alg.1 L9 | one number δ from the post-τ copy, sent back | δ | `cut.scalar_down` |
| Alg.1 L10 | client step along its random direction (u on the √d-sphere, Eq.3) | client update | – |
| Alg.1 L11, Eq.7 | each client uploads; x ← x + η_g·mean(x_m − x) for client models and server copies | averaging | `weights.client_up`; server copies not charged (inside the Split Server) |

**Eq.7's printed sign:** it would move the model the wrong way. We use the form
from the paper's proof, as both codebases do.

## What the paper leaves open (NOT SPECIFIED) and our choice

| Item | Paper | Our choice |
|---|---|---|
| Perturbations per step P | main text: one; P appears only in the appendix proofs | P = 1 |
| Direction u | Eq.3: uniform on the √d-sphere | sphere, d = trainable parameters of the perturbed model (`zo_dist: sphere`) |
| BN running stats under the ± forwards | not mentioned | client: only the clean h moves them, h⁺/h⁻ undone (`bn_restore_client: true`); server: it has no clean forward, so all its forwards move them (2τ in Eq.5, 2 in Eq.6) |
| Eq.7 weight under partial participation | w_m = 1/M, all M clients (p.5) | 1/\|S\| over the sampled clients; 1/M would halve the global step |
| Eq.7 and BN running stats | Eq.7 is about parameters | applied to every floating-point entry, running mean/var included; the integer batch counter keeps the global value |
| L11 "broadcasts x_c to all clients" | after every round | one pull per sampled client per iteration (L3); see the readings below |
| End of a round | not said | a group shrinks below 5 when fewer clients have batches left |
| 2 or 3 embeddings per batch | Alg.1 L5 lists h⁺, h⁻; p.4 and Eq.5 need h | 3 (h, h⁺, h⁻) |
| How labels reach the server | p.3: the Split Server holds y | sent with h every batch (`cut.labels_up`) |
| What a round is | Alg.1: one sample ξ per round; Table 1 says "epochs" | one batch per sampled client, then Eq.7 |
| Participation per step | 50% (5 of 10), choice of the 5 not said | **all 10** (benchmark, like every method); with `sampled_clients=5`, 5 drawn uniformly among the clients with batches left (fair sampling) |
| Learning rates | Table 6 (η_c = 0.005 < η_s = 0.01, η_g = 0.3); Thm 4.1/4.3 need η_c = τη_s, Cor. 4.4 sets η_g = √(τM); p.5 writes η_s^t, η_c^t | Table 6, constant; τ = 2 from p.8 and Table 1 |
| Momentum, weight decay, schedule | none mentioned | none (plain ZO-SGD) |
| "On the fly" overlap (p.4-5) | the server starts on h while h± are in flight | run sequentially: changes time only, not bytes or the result |
| Evaluation | not said | the global x_c + x_s, every round |

### Readings we did not take, and their bytes
For the benchmark run: 10 clients × 24 batches × 11 rounds = 2,640 client batches,
6,000 images per client per round.

| Reading | Cut | Weights |
|---|---|---|
| **Ours:** 3 embeddings, aggregate every batch | act 16,220,160,000 B | 14,467,453,440 B |
| 2 embeddings (Alg.1 L5 read literally) | act 10,813,440,000 B (−5,406,720,000 B) | same |
| Aggregate once per local epoch | same | 602,810,560 B (all 10 clients) |
| L11 broadcast to all 10 clients after every iteration | same | ≥ 14,467,453,440 + 7,233,726,720 B (≥ 48 iterations per round × 10 downloads, instead of one pull per participation) |

Our total: 16,220,160,000 + 5,280,000 (labels) + 10,560 (δ) + 14,467,453,440 =
30,692,904,000 B = 29,271.03 MiB. The sphere and the BN restore change no bytes.

### Typos and inconsistencies in the paper
- Alg.1 L5 sends only h⁺, h⁻, but the text (p.4) sends {h, h⁺, h⁻}, and Eq.5 needs h.
- Alg.1 L7 says "compute g … according to (5)", but Eq.5 defines δ, and L8 uses G.
- Alg.1 lines 2 and 4 are both "for each client in parallel".
- Eq.7 is printed as x − η_g·Σ(x_m − x); the proof uses +.
- Table 6 has η_c < η_s, which contradicts Thm 4.1/4.3 (η_c = τη_s). η_g = 0.3 contradicts Cor. 4.4.
- Cor. 4.2/4.4 set d_c = √(d/τ); the discussion (p.6) says O(d/√τ).
- Table 1 says "epochs", while the text says "global communication rounds".

## Changes from the original port

| | Original port | Now |
|---|---|---|
| Aggregation | once per round (24 client steps between aggregations) | after **every step**, as in Alg.1 |
| Client sampling | all 10 clients, one after another | all 10 per step (2026-12-22; was 5 of 10 per step, now the optional cell) |
| Client model traffic | one round trip per client per round | one pull + one upload per client batch (L3, L11) |
| Server-copy averaging | charged as Server-model FedAvg | not charged: the paper averages them inside the Split Server |
| Init | ImageNet-pretrained, frozen BatchNorm | random, like every method |
| Memory | all 10 server copies in the server value | global + the copy being trained; other sampled copies listed separately |
| Direction u (2026-12-22 audit) | Gaussian (both codebases) | uniform on the √d-sphere, as Eq.3 |
| Client BN stats (2026-12-22 audit) | moved by h, h⁺ and h⁻ (as the reference) | moved by the clean h only; h⁺/h⁻ undone (as HO-SFL) |

`zo_dist=gaussian bn_restore_client=false` gives the earlier port back, bit for bit.
The Colab result 20.08% / 29,271.03 MiB was measured **before** the audit changes,
so it has to be re-run.

## Deliberate differences from the paper
- **Fair sampling:** clients are picked at random among those with batches
  left, so every client uses all its data every round. The paper doesn't say
  how its 5 are chosen.
- **Batch 256** for the reported run (the batch every method uses); the paper
  uses 32.
- **Batches of size 1 are skipped** (as in the reference); none occur here.

## Checked by
- **`test/check_accounting.py`:** exact bytes for every category with 3
  clients and K = 2, and every breakdown row against the paper's formula.
  `test_mu_splitfed_iteration` checks:
  - ‖u‖ = √d, and that u is regenerated identically from its seed;
  - τ server ZO steps and one client step;
  - one scalar down per client;
  - the client BN stats equal one clean forward, while the server's still move;
  - Eq.7 with η_g, with the integer buffers kept.
- **The breakdown printed at the end of each run:** rows C1–C4, W1, W2 and W5,
  each with ✓.
