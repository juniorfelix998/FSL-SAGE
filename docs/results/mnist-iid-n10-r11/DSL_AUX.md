# DSL-Aux (decoupled SL via auxiliary loss): MNIST IID, 10 clients, 11 rounds

**Paper:** Zihad, Owino, Tang, Huang, *Decoupled Split Learning via Auxiliary Loss*, arXiv:2601.19261v2 (2026).

**Code:** the paper releases none, so this is a **reimplementation** written from Algorithm 1 (p.3), Sec. III-B/C and
Sec. IV-A. The co-author's experiment script was used only to settle what the paper leaves open. It has **not yet
reproduced** the paper's own numbers (Fig. 4, ResNet-110 / CIFAR). See [`docs/DSL_AUX_BREAKDOWN.md`](../../DSL_AUX_BREAKDOWN.md).

**Run:**
- Colab T4, ResNet-18, middle cut, seed 200;
- batch 256, random init;
- **all 10 clients train every round**, one after another, on one shared client model and aux head (relay);
- SGD lr 0.001, momentum 0.9 (the paper's own setting, Sec. IV-A); weight decay 1e-4 (not in the paper; taken from the co-author's script).

```
python main.py rounds=11 save=False device=cuda algorithm=dsl_aux \
    model=resnet18 dataset=mnist cut=middle seed=200 comm_threshold_mb=204800 measure_memory=true
```

| Result | Value |
|---|---:|
| Test accuracy (client model → server model) | **98.80%** |
| Communication, total | **5457.33 MiB** (Cut 5161.29 + Weights 296.04) |
| Client memory | **105.09 MiB** |
| Server memory, per device (table value) | **136.22 MiB** |
| Server memory, total for all clients' state | **136.22 MiB** |
| Latency | **606.01 s** |

Every breakdown row ✓. Units: MiB = 1024² bytes (the benchmark table's "MB").

## How DSL-Aux works here

Each round, clients 0 to 9 take turns on the **same** client model M_b and aux head C_a. Per mini-batch:

1. **Client trains alone** (Alg. 1 L4–12).
   - The client runs the batch through M_b and gets z.
   - It computes cross-entropy on its aux head C_a, a single linear layer on the flattened z (Sec. IV-A).
   - It updates M_b and C_a from that loss only.
2. **Upload** (L8). The client sends z (computed before its update) and the labels to the server.
3. **Server trains alone** (L14–20). The server trains its single model M_t on z with the real output loss.
   **Nothing comes back** (Sec. III-B: the gradient "is not transmitted to the client"; λ = 0, Sec. III-C).

When a client finishes its 24 batches, it hands M_b + C_a to the next client, and client 9 hands them back to client 0
for the next round. The paper does not describe more than one client; this relay is what the co-author's script does.
There is no averaging anywhere.

## Inputs

- **Images per client:** 6,000, in 24 batches (23 × 256 + 1 of 112).
- **One activation per image:** 128 channels × 4 × 4 × 4 B = 8,192 B. One label: 8 B.
- **Client model M_b:** 2,740,048 B = 2.6131 MiB.
- **Server model M_t:** 42,025,080 B = 40.0782 MiB.
- **Aux head C_a:** Linear(2048, 10) = 20,490 params = 81,960 B = 0.0782 MiB.
- **One relay (M_b + C_a):** 2,822,008 B = 2.6913 MiB.
- **Client batches:** 10 × 24 × 11 = **2,640**. **Handovers:** 10 × 11 = **110**.

## Communication: 5457.33 MiB

| What is sent | Per transfer (MiB) | Count | MiB |
|---|---:|---:|---:|
| C1 activations z, every mini-batch (Alg. 1 L8) | 2.0000 (1.9531 on average, with the batch of 112) | 2,640 | 5156.25 |
| C2 labels with them (L15; footnote 1, p.1) | 0.0020 | 2,640 | 5.04 |
| C3 gradient back to client (Sec. III-B: never sent) | – | 0 | 0.00 |
| W1 relay of M_b + C_a, client i → i+1 (not specified by the paper) | 2.6913 | 110 | 296.04 |
| W2 any averaging (none in the paper) | – | 0 | 0.00 |
| **Total** | | | **5457.33** (Cut 5161.29 + Weights 296.04) |

**Exact bytes:**

| | Formula | Bytes |
|---|---|---:|
| Cut | 6,000 × (8,192 + 8) × 110 | 5,412,000,000 |
| Weights | (2,740,048 + 81,960) × 110 | 310,420,880 |
| **Total** | | **5,722,420,880 = 5457.33 MiB** |

The Colab log's GiB line agrees: 5.040 + 0.289 = 5.329 GiB.

- **95% of the traffic is the cut.** Every image is uploaded once per round with its label. The cut is the same as Han et al.'s and FedSplitX's (5161.29).
- **Half of a full-backprop cut.** HO-SFL sends the same activations plus an equal-sized gradient back (10317.54). DSL-Aux's cut is exactly that minus the gradient half (5156.25). This is the paper's Obs. 2 ("~50% less communication").
- **Weights are exactly half of Han et al.'s** (296.04 vs 592.08).
  - Both move the same M_b + C_a (2.6913 MiB) 110 times.
  - Han et al. averages: every client uploads and downloads (2 × 110 transfers).
  - DSL-Aux relays: each client sends one copy, to the next client (110 transfers).
- **The relay is our choice, not the paper's.** The paper describes one client only; its Fig. 5 counts only z. With one client nothing moves and Weights is 0 (`test_dsl_aux`, `check_accounting.py`).

Code: `src/algos/dsl_aux.py`: `client_step` (Alg. 1) and `aggregate` (the relay).

## Memory

| Client: 105.09 MiB | MiB |
|---|---:|
| Client model: params 2.61 + grads 2.61 + momentum 2.61 | 7.82 |
| Aux head: params 0.08 + grads 0.08 + momentum 0.08 | 0.23 |
| Working memory: autograd activations 94.02 + input batch 3.00 + small outputs 0.01 | 97.03 |
| **Total** | **105.09** |

| Server | MiB |
|---|---:|
| Server model: params 40.08 + grads 40.05 + momentum 40.05 | 120.18 |
| Working memory: one uploaded batch (2.00) + autograd activations 14.04 + small outputs | 16.05 |
| **Per device (table value)** | **136.22** |
| + other clients' state | none |
| **Total for all clients' state** | **136.22** |

- **The client is the same as Han et al.'s (105.09).** It has the same client model, the same flattened head and the same SGD with momentum, and the same backward pass through the stem, layer1 and layer2.
- **The server is the smallest total in the table (136.22).**
  - There is one server model, with SGD momentum (120.18).
  - There is no global copy and no per-client copies: Han et al. holds those (1257.89 in total), and so does FedSplitX (1324.61).
  - It never holds more than one uploaded batch.
- **Held-across-cut = 0.** The client finishes its backward and step before it uploads, and it never waits for the server. This is the mechanism behind the paper's Obs. 3.
- **Parallel vs one after another.** The protocol is sequential by design: client i + 1 starts from client i's model. So "one at a time" *is* the protocol, not a simplification, and nothing else would sit on a server running clients in parallel.
- **System peak:** 97.03 MiB live; 225.26 with all model bytes added. The log's overhead note mentions "N−1 extra client models". That note is generic; here the 10 clients share one model, so the 34.72 MiB of overhead is the dataset, the cuDNN workspace and fragmentation.

## Time

| | Value |
|---|---:|
| Latency | **606.01 s** |
| Client compute (mean per client over 11 rounds) | 3.16 s |
| Server compute (mean per client over 11 rounds) | 1.87 s |

- **About the same as Han et al. (586.71 s, +3%).** Both run a client forward/backward, an aux head and a server forward/backward on every batch. Han et al. also averages; DSL-Aux doesn't. A 3% difference is within the run-to-run noise of a T4 wall-clock.
- **The compute times are CPU-clock timings** that do not wait for the GPU; compare latency, not the compute times.
- The paper's Obs. 4 (DSL is slower per epoch than conventional SL) needs a conventional-SL run on the same setup. None is in this table yet, so Obs. 4 is neither confirmed nor refuted here.

## Accuracy

**98.80%.** After every round, the 10,000 test images go through M_b → M_t, as the paper returns them (Alg. 1 L23). The aux head is not used at test time.

- **How it learned.**
  - The client learns only from its local aux loss; the server learns from the real output loss on activations that keep changing under it.
  - By round 10: the training accuracy of the client's aux head is 1.00, aux loss 0.01, server training loss 0.01, test loss 0.04. (The `avg tr acc` in the log is the aux head's accuracy, not the server's.)
- **Compared with the others.**
  - It is 0.11 points below Han et al. (98.91%), which uses the same head and momentum with lr 0.01 and averaging.
  - It is 0.33 below CSE-FSL (99.13%), and 2.5 above FedSplitX (96.28%).
  - This comes with no gradient across the cut, no averaging and a 10× smaller lr.
- **Compared with the paper.**
  - The method behaved as the paper describes. The client trained only on its local loss, nothing crossed back over the cut, and the full model still reached high accuracy (Obs. 1).
  - The paper's setting is ResNet-110 on CIFAR-10/100 for 50 epochs. So this run is **not** a reproduction of its Fig. 4 (CIFAR-10 DSL ≈ 80–85%). That reproduction is still open.

## Differences from the paper (deliberate, for a fair benchmark)

- **ResNet-18 at the middle cut** instead of ResNet-110 with 12/17/26 client blocks, the same cut as every method.
- **MNIST, 10 clients, all every round, 11 rounds** instead of CIFAR with N ∈ {1, 5, 10} for 50 epochs.
- **Batch 256**, the batch every method uses. The paper uses 128 (an optional notebook cell, not reported).
- **Random init**, like every method.
- **Labels and the relay are charged.** The paper's Fig. 5 counts only z.
- **Not given in the paper, chosen here:**
  - the multi-client relay;
  - weight decay 1e-4;
  - no lr schedule;
  - the flattened head input;
  - the head init N(0, 0.05);
  - not forming the unused ∂L/∂z at the server.
