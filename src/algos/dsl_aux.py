# ------------------------------------------------------------------------------
# DSL-Aux -- "Decoupled Split Learning via Auxiliary Loss"
# (Zihad, Owino, Tang & Huang, arXiv:2601.19261v2).
#
# PROVENANCE: AI-ASSISTED NO-CODE REIMPLEMENTATION (CLAUDE.md): the paper
# releases no code. It follows the PAPER -- Algorithm 1 (p.3), SIII-B/C and the
# setup in SIV-A (p.4-5). The co-author's experiment script
# juniorfelix998/sl-fl-dgl@6173161 `cifar-10/sl/split-2/sl_dsl.py` (`train_dgl`)
# was used only as a cross-check, and only for what the paper leaves open (the
# multi-client relay, weight decay). Its bugs are NOT ported:
#   * its aux MLP's first Linear is swapped for a new one on the first forward
#     (hardcoded in_size=8/input_features=64 are wrong at split-2), AFTER the
#     optimizer was built, so that layer never trains;
#   * it builds 3 conv blocks in the aux net that forward() never uses;
#   * it counts neither the labels nor the client-model relay.
# Not yet checked against the paper's own numbers (Fig. 4, ResNet-110 /
# CIFAR); that reproduction is a separate task.
#
# LINE MAP (Algorithm 1 -> code)
#   L1-2   epochs / mini-batches            -> the shared loop (_run_fl_algorithm)
#   L4-6   z = M_b(x), y~ = C_a(z)          -> client_step, phase('client')
#   L8     send {z_i} to the server         -> client_step: charge_cut_activation
#          (labels too: L15 needs y_i at the server, footnote 1 p.1)
#                                           -> client_step: charge_cut_labels
#   L9-12  L_aux, grads, client + C_a steps
#          (both with eta_b)                -> client_step, phase('client')
#   L14-20 server forward, L, step on theta_t;
#          dL/dz is NOT sent (SIII-B;
#          lambda = 0, SIII-C)              -> client_step, phase('server'),
#                                              on z.detach(); no charge_cut_gradient
#   L23    return M_b, M_t, C_a; inference  -> full_model = M_t(M_b(x)), C_a dropped
#   (N>1)  the next client continues from
#          the previous one's M_b, C_a      -> __init__ (one shared M_b, C_a,
#                                              optimizers); aggregate() charges
#                                              the relay
#
# NOT SPECIFIED by the paper (our choice)
#   * multi-client protocol for N = 5/10: sequential relay of ONE shared M_b and
#     C_a, client i -> i+1, plus the wrap back to client 0 (N handovers per
#     round, same rule as vanilla_sl; none when N = 1). This is what the co-author's script does
#     (one model, one optimizer pair across clients). Charged as
#     weights.client_relay, one transmission of M_b + C_a per handover.
#   * weight decay: 1e-4 (the co-author's script); the paper gives only
#     SGD, momentum 0.9, lr 0.001 (SIV-A). One lr for eta_b and eta_t.
#   * lr schedule: none (none in the paper or the script).
#   * C_a input: z flattened (SIV-A: "a single fully-connected layer that maps
#     the activations z to 10/100 classes, plus a softmax layer"); no pooling.
#   * C_a init: N(0, 0.05) for weight and bias (LinearGradScalarAuxiliaryModel).
#   * L_aux: cross-entropy (implied by the softmax), as log_softmax + NLL.
#   * labels: sent with every batch.
#   * server step order: strictly after the client step, as in the box (the
#     text's "in parallel" would not change the bytes or the per-device memory).
#     The server therefore trains on z computed before the client's L11 step.
#   * dL/dz at the server: SIII-B says the server "internally compute[s]" it;
#     it is never used or sent, so we do not form it (z.detach(), as in the
#     co-author's script). 0 bytes either way; the server skips one unused
#     input-gradient (128x4x4 x B floats) of compute and memory.
#   * E epochs vs rounds: the paper's E = 50 epochs maps to rounds x one local
#     epoch per client (benchmark protocol).
#   * data partition and visiting order: per the benchmark (IID shards; clients
#     0..N-1 in turn each round, the shared loop's order).
#   * BatchNorm: train-mode batch statistics on the batched forward (Alg.1 L4's
#     per-sample loop is notation).
#
# DIFFERENCES FROM THE PAPER (benchmark protocol, docs/METRICS.md)
#   * ResNet-18 middle cut (client = stem, layer1, layer2; z = 128x4x4) instead
#     of ResNet-110 with 12/17/26 client blocks. The paper's "middle" (17 of 54
#     blocks) is still inside Stage 1, ~31% depth.
#   * MNIST 32x32x3, 10 clients, batch 256, 11 rounds instead of CIFAR, batch
#     128, 50 epochs. Batch 128 is an optional notebook cell.
#   * Labels and the relay are charged; the paper's Fig. 5 counts neither.
#
# WHY IT IS DECOUPLED: the client's only training signal is its local L_aux and
# it finishes its backward BEFORE the server runs, so nothing is charged to
# cut.grad_down and no client graph is held across the cut. These are the
# paper's Obs. 2 (~50% less cut traffic than conventional SL) and Obs. 3 (lower
# peak client memory), both asserted in test/check_accounting.py. The paper also
# predicts DSL is slower per epoch than conventional SL (Obs. 4): the aux head is
# extra client compute.
# ------------------------------------------------------------------------------
import torch

from algos import register_algorithm, FLAlgorithm
from models.aux_models.simple_conv import LinearGradScalarAuxiliaryModel

# ------------------------------------------------------------------------------
@register_algorithm("dsl_aux")
class DSLAux(FLAlgorithm):

    def __init__(self, *args, **kwargs):
        super(DSLAux, self).__init__(*args, **kwargs)
        self.__install_paper_auxiliary_head()

        # NOT SPECIFIED (N > 1): one shared M_b and C_a relayed client to
        # client, as in vanilla_sl.py. Aliasing one object across clients is
        # the simulation of the handover; aggregate() charges it.
        shared_model = self.clients[0].model
        shared_aux = self.clients[0].auxiliary_model

        # SIV-A: SGD, lr 0.001, momentum 0.9; weight decay NOT SPECIFIED -> 1e-4
        # (co-author's script); no lr schedule. Alg.1 L11-12 use eta_b for both
        # M_b and C_a; L20 uses eta_t, given the same value.
        sgd = lambda params: torch.optim.SGD(
            params, lr=float(self.cfg.get('lr', 0.001)),
            momentum=float(self.cfg.get('momentum', 0.9)),
            weight_decay=float(self.cfg.get('weight_decay', 1e-4)))
        client_opt = sgd(shared_model.parameters())
        shared_aux.set_optimizer_lr_scheduler(sgd(shared_aux.parameters()))
        for c in self.clients:
            c.model = shared_model
            c.auxiliary_model = shared_aux
            # drop the harness-default aux's optimizer so that model can be freed
            c.aux_optimizer = shared_aux.optimizer
            c.optimizer = client_opt
            c.lr_scheduler = None
        self.server.optimizer = sgd(self.server.model.parameters())
        self.server.lr_scheduler = None

        self.aggregated_client = shared_model

    # -- paper SIV-A: a single FC layer + softmax at the cut ---------------
    def __install_paper_auxiliary_head(self):
        '''Swap the harness-default auxiliary model for the paper's head.

        Width is measured, not assumed: a one-sample forward through the client
        model gives the cut activation, and the server model applied to it gives
        the class count. This keeps the head correct across cuts and datasets.
        '''
        sample = next(iter(self.test_loader))[0][:1].to(self.device)
        # eval mode for the probe: BatchNorm rejects a 1-sample batch while
        # training, and the probe must not disturb running stats either.
        was_training = (self.clients[0].model.training, self.server.model.training)
        self.clients[0].model.eval()
        self.server.model.eval()
        try:
            with torch.no_grad():
                z = self.clients[0].model(sample)
                n_input = int(z.flatten(1).shape[1])
                n_output = int(self.server.model(z).shape[1])
        finally:
            self.clients[0].model.train(was_training[0])
            self.server.model.train(was_training[1])

        self.clients[0].auxiliary_model = LinearGradScalarAuxiliaryModel(
            n_input=n_input, n_output=n_output,
            server=self.server, device=self.device,
        ).to(self.device)

    def full_model(self, x):
        return self.server.model(self.aggregated_client(x))

    def special_models_train_mode(self, t):
        self.clients[0].auxiliary_model.train()

    def special_models_eval_mode(self):
        self.clients[0].auxiliary_model.eval()

    # the local auxiliary classifier head is resident on the client device
    def client_side_modules(self, i):
        return [self.clients[i].model, self.clients[i].auxiliary_model]

    def client_side_optimizers(self, i):
        return [self.clients[i].optimizer, self.clients[i].auxiliary_model.optimizer]

    def server_side_extra_memory(self):
        # One server model, and each uploaded z is consumed by the server step
        # of the same batch: a parallel server would hold nothing more than
        # one client's work.
        return []

    # -- Algorithm 1 -------------------------------------------------------
    def client_step(self, rd_cl_ep_it, x, y):
        t, i, j, k = rd_cl_ep_it

        # --- Alg. 1 L4-L12: client forward + LOCAL backward ---------------
        # The client's update depends on nothing from the server. Its whole
        # graph is built and freed inside this block, so no activations are
        # retained across the cut (paper Obs. 3).
        with self.phase('client', i):
            self.clients[i].optimizer.zero_grad()
            self.clients[i].auxiliary_model.optimizer.zero_grad()

            z = self.clients[i].model(x)
            aux_out = self.clients[i].auxiliary_model.forward_inner(z.flatten(1))
            aux_loss = self.criterion(aux_out, y)
            aux_loss.backward()

            self.clients[i].optimizer.step()
            self.clients[i].auxiliary_model.optimizer.step()

            with torch.no_grad():
                _, aux_pred = torch.max(aux_out.data, 1)
                train_correct = aux_pred.eq(y.view_as(aux_pred)).sum().item()

        # --- Alg. 1 L8: send activations (one way, no gradient returns) ---
        smashed_data = z.detach()
        self.charge_cut_activation(smashed_data)
        self.charge_cut_labels(y)     # L15: the global loss is evaluated server-side

        # --- Alg. 1 L13-L20: server forward + backward for its OWN weights -
        # dL/dz is never transmitted (SIII-B), and since it is unused it is not
        # even formed (z is detached): no `charge_cut_gradient`, no backward
        # into the client.
        with self.phase('server', i):
            self.server.optimizer.zero_grad()
            out = self.server.model(smashed_data)
            loss = self.criterion(out, y)
            loss.backward()
            self.server.optimizer.step()

        return {
            'acc': train_correct / y.size(dim=0),
            'loss': loss.item(),
            'aux_loss': aux_loss.item(),
        }

    def aggregate(self):
        # Nothing is averaged (the paper has no aggregation), but the shared
        # M_b + C_a move from each client to the next and once more back to
        # client 0 for the next round: num_clients one-way handovers per round,
        # one transmission of both modules each. With a single client (the
        # paper's N = 1) the model never leaves it, so nothing is charged.
        if len(self.clients) < 2:
            return {}
        relayed = torch.nn.ModuleList(
            [self.aggregated_client, self.clients[0].auxiliary_model])
        for _ in self.clients:
            self.charge_weights_relay(relayed)
        return {}

# ------------------------------------------------------------------------------
