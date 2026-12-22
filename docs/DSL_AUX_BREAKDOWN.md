# DSL-Aux (decoupled split learning via auxiliary loss): paper vs our code

**Source:** Zihad, Owino, Tang, Huang, *Decoupled Split Learning via Auxiliary
Loss*, arXiv:2601.19261v2 (8 Feb 2026). In the paper the method is "DSL" and the baseline is "CSL" (conventional SL).

**No public code.** This is a **reimplementation**, written from the paper:
- Algorithm 1 (p.3);
- Sec. III-B and III-C (p.3–4);
- Sec. IV-A (p.4–5: setup and hyperparameters).

The co-author's experiment script `juniorfelix998/sl-fl-dgl@6173161`
`cifar-10/sl/split-2/sl_dsl.py` (`train_dgl`) was used only to cross-check and to
settle what the paper leaves open. Report it as a reimplementation. It has **not yet reproduced** the paper's Fig. 4 (see
the last section). Code: `src/algos/dsl_aux.py` (`algorithm=dsl_aux`); its header maps every line to the code.

## The model at the benchmark's middle cut

The paper splits a CIFAR ResNet-110 (3 stages × 18 blocks). The client keeps 12, 17 or 26 blocks (shallow / middle / deep; Fig. 3, p.4). Its
auxiliary classifier is "**a single fully-connected layer that maps the activations z to 10/100 classes, plus a
softmax layer**" (p.5).

| | Paper (ResNet-110) | Our ResNet-18, middle cut |
|---|---|---|
| Client M_b | 12 / 17 / 26 blocks; "middle" is still in Stage 1 (~31% depth) | stem + layer1 + layer2, 2,740,048 B (2.61 MiB) |
| Server M_t | the remaining blocks + classifier | layer3 + layer4 + fc, 42,025,080 B (40.08 MiB) |
| Cut activation z | 16×32×32 (shallow / middle), 32×16×16 (deep) | 128×4×4 = 2,048 per sample (8,192 B) |
| Aux C_a | one FC + softmax (whether z is flattened or pooled is not stated) | flatten + Linear(2048, 10) + log_softmax: 20,490 params = 81,960 B |

## Algorithm 1, line by line

| Line | Paper | What happens | Code (`dsl_aux.py`) | Charged as |
|---|---|---|---|---|
| 1–2 | "for epoch e … for each mini-batch ℬ" | epochs and batches | the shared loop | – |
| 4–6 | z_i = M_b(x_i), ỹ_i = C_a(z_i) | client forward and aux head | `client_step`, `phase('client')` | – |
| 8 | "Send {z_i} to server" | upload z | `client_step`: `charge_cut_activation` | C1 `cut.act_up` |
| 15 | "for each activation z_i with label y_i" | the server needs y_i (footnote 1, p.1: labels are shared in SL) | `client_step`: `charge_cut_labels` | C2 `cut.labels_up` |
| 9–12 | L_aux = (1/B) Σ ℒ_aux(ỹ_i, y_i); θ_b, θ_a ← … − η_b ∇ | CE (log_softmax + NLL); SGD on M_b and C_a | `client_step`, client phase | – |
| 14–20 | ŷ = M_t(z), L, θ_t ← θ_t − η_t ∇_{θt} L | server trains on the detached z | `client_step`, `phase('server')` | – |
| – | Sec. III-B: "this gradient is **not transmitted** to the client"; λ = 0 (Sec. III-C) | ∂L/∂z is discarded | no `charge_cut_gradient` | C3 `cut.grad_down` = 0 |
| 23 | "return M_b, M_t, C_a" | test accuracy of M_t∘M_b; C_a unused | `full_model` | – |
| N > 1 | **not described** | one shared M_b + C_a relayed client i → i+1, plus the wrap back to client 0 | `__init__` (aliasing), `aggregate()` | W1 `weights.client_relay` |
| – | no aggregation anywhere | – | – | W2 FedAvg = 0 |

The order in the box is kept: the client finishes its step (L11–12) before the server runs (L14–20). So the server
receives z computed **before** the client update (L5), and no client graph is alive while the server works.

## NOT SPECIFIED: our choice

| Item | Paper | Our choice | Why |
|---|---|---|---|
| Multi-client protocol (N = 5, 10) | silent | sequential relay of one shared M_b + C_a, N handovers per round (0 when N = 1) | what the co-author's script does (one model, one optimizer pair); the same rule as `vanilla_sl` |
| Weight decay | silent | 1e-4 | the co-author's script |
| lr schedule | silent | none | none in the script either |
| η_b vs η_t | one lr, 0.001 | both 0.001 | – |
| C_a input | "single FC" | flatten, no pooling | the literal reading |
| C_a init | silent | N(0, 0.05) for weight and bias | the existing `LinearGradScalarAuxiliaryModel` |
| ℒ_aux | "softmax" | cross-entropy | implied by the softmax |
| Labels | used at the server (L15), not counted in Fig. 5 | sent and charged with every batch | conventions: labels are charged when the server computes a loss |
| Client/server timing | box: in sequence; text: "in parallel" | in sequence | does not change bytes or per-device memory |
| ∂L/∂z at the server | "internally compute[s]" it (Sec. III-B), unused | not formed (z detached), as in the co-author's script | 0 bytes either way; skips one unused input-gradient |
| E epochs | 50 | rounds × one local epoch per client | benchmark protocol |
| Partition / visiting order | silent | IID shards; clients 0..N−1 in turn each round | benchmark protocol |
| BatchNorm | per-sample loop in the box (notation) | batched forward, train-mode batch statistics | – |

## Benchmark settings vs the paper

| | Paper (Sec. IV-A) | Benchmark |
|---|---|---|
| Model / cut | ResNet-110, 12/17/26 client blocks | ResNet-18, middle cut |
| Data | CIFAR-10/100 | MNIST 32×32×3, IID |
| Clients | N ∈ {1, 5, 10} | 10, all every round |
| Optimizer | SGD, momentum 0.9, lr 0.001 | the same, plus wd 1e-4 |
| Batch | 128 | 256 (128 is an optional notebook cell, not reported) |
| Length | 50 epochs | 11 rounds (one local epoch per client each) |

## Communication (closed form)

Per round with N clients, each with b minibatches. Here the minibatches cover all 6,000 images: 23 × 256 + 112.

| Row | Count | Bytes per transfer |
|---|---|---|
| C1 activations | N × b | batch × 8,192 |
| C2 labels | N × b | batch × 8 |
| C3 gradient | 0 | – |
| W1 relay M_b + C_a | N (0 if N = 1) | 2,740,048 + 81,960 = 2,822,008 |
| W2 FedAvg | 0 | – |

For the benchmark (N = 10, R = 11):

| | Bytes | MiB |
|---|---|---|
| C1 | 6,000 · 8,192 · 10 · 11 = 5,406,720,000 | 5156.25 |
| C2 | 6,000 · 8 · 10 · 11 = 5,280,000 | 5.04 |
| **Cut** | 5,412,000,000 | **5161.29** |
| W1 | 2,822,008 · 10 · 11 = 310,420,880 | 296.04 |
| **Weights** | 310,420,880 | **296.04** |
| **Total** | 5,722,420,880 | **5457.33** |

For comparison, the paper's Fig. 5 is only fp32 z: 3277 MB = 50,000 × 65,536 B. That matches one pass over the 50k CIFAR
training images, not the "over training, single client, N = 10" the text states.

## Changes from the earlier port

- **Clients.** Before, each client had its own independent M_b and C_a, and only client 0's M_b was evaluated, with a server
  trained on all ten clients' activations. Now one shared M_b + C_a is relayed and charged (`weights.client_relay`).
- **Optimizer.** It used to inherit the harness's Adam (lr 1e-3, wd 1e-4). Now it uses the paper's SGD (lr 0.001, momentum 0.9), wd 1e-4, and no scheduler.
- **Breakdown.** There used to be no paper rows. Now `PAPER_COMPONENTS['dsl_aux']` (C1–C3, W1–W2) and `test_dsl_aux` exist.

## The co-author's script: what was not ported

`sl_dsl.py` (`train_dgl`) was checked but is not the specification:
- **Aux head.** Its aux net is a pooled 3-layer MLP, not the paper's single FC.
- **Untrained first layer.** `in_size=8` / `input_features=64` are hardcoded and wrong at split-2. So `classifier[0]` is replaced by a new
  `Linear(128, 256)` on the first forward, **after** the optimizer was built. That layer never trains.
- **Dead parameters.** It builds three conv blocks in the aux net that `forward()` never uses. They still sit in the optimizer.
- **Uncounted traffic.** It counts neither the labels nor the relay of the shared model between clients.
- **Its partition.** It uses Dirichlet α = 0.5 in `main` and evaluates once per epoch.

## Reproduction (not yet done)

CLAUDE.md requires reproducing the paper before DSL-Aux is ranked. Targets, read from Fig. 4 (p.5) at 50 epochs:
- **CIFAR-10:** CSL ≈ 84–86%; DSL ≈ 78–83 (shallow), 80–83 (middle), 82–85 (deep).
- **CIFAR-100:** CSL ≈ 54–57%; DSL ≈ 47–51, 49–53, 53–57.

These are plot readings, ±2 pts. The gap goes here once the run is done.
