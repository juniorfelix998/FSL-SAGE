# ------------------------------------------------------------------------------
# Per-component communication & memory breakdown, labelled by the paper step
# each transfer comes from.
#
# WHY: the benchmark table gives one number per column (Cut, Weights, ...). That
# number is a sum of several protocol steps -- smashed-data uploads, labels,
# client FedAvg, auxiliary-model transfers -- and a reader cannot check it
# against the paper without knowing which step contributed what. Every row here
# names the step, cites where the paper defines it, and shows
#     count  x  size per transfer  =  MiB
# next to the count the paper's schedule predicts, so a ✗ means our run did not
# follow the paper.
#
# Units are MiB (1024**2 bytes), the same unit as the benchmark table's "MB"
# columns.
#
# CSE-FSL, FSL-SAGE, HO-SFL, MU-SplitFed, FedSplitX and Han et al. have paper-labelled rows; any other method
# falls back to the raw ledger categories.
# ------------------------------------------------------------------------------
import math

MB = 1024 ** 2

SERVER_FEDAVG_NAME = 'Server-model FedAvg'
SERVER_FEDAVG_HOW = (
    "network traffic for averaging per-client copies of the SERVER-side model "
    "(weights.server_up + weights.server_down). Communication counts only what "
    "crosses a network, so this is 0 when the copies are averaged on the "
    "server that holds them (FedSplitX, MU-SplitFed, SplitFedv1, Han et al.) "
    "and 0 for any "
    "method that keeps a single server model."
)


# -- expected-count schedules ----------------------------------------------------
# `s` is the schedule dict produced by FLAlgorithm.schedule().
def _uploads_every_h(s):
    '''Smashed-data uploads on the LAST batch of every h-batch window (paper
    batch k = h, 2h, ... <= K): floor(K/h) per client per round.
      CSE-FSL : Eq.(8) / Fig.2 -- server gets g_{x_c^{t,h-1}} "when m = h"
      FSL-SAGE: Alg.1 l.11 / Alg.3 l.3 -- k in [K], k = 0 mod K/Q'''
    h = s['h']
    per_round = sum(
        (e * it) // h for e, it in zip(s['epochs'], s['iters_per_epoch'])
    )
    return per_round * s['rounds']


def _per_client_per_round(s):
    return s['num_clients'] * s['rounds']


def _initial_plus_per_round(s):
    '''FSL-SAGE Alg.2: broadcast x_c^0 (l.4) + x_c^{t+1} after every round (l.8).'''
    return s['num_clients'] * (s['rounds'] + 1)


def _aux_down_every_l(s):
    '''FSL-SAGE: aligned aux model sent to each client in rounds t % l == 0.'''
    return s['num_clients'] * math.ceil(s['rounds'] / s['l'])


def _sampled_per_round(s):
    '''FedSplitX Alg.1 L3: S sampled clients per round, one transfer each:
    S x R.'''
    return s['S'] * s['rounds']


def _relay_handovers(s):
    '''Sequential-SL relay of one shared client model: client i -> i+1 and the
    wrap back to client 0, so N handovers per round; none with one client
    (nothing moves). DSL-Aux: NOT SPECIFIED in the paper, the co-author's
    script relays one model.'''
    n = s['num_clients']
    return 0 if n < 2 else n * s['rounds']


def _never(s):
    return 0


def _every_batch(s):
    '''HO-SFL: one transfer per client batch -> N x R x batches per round.'''
    return sum(e * it for e, it in zip(s['epochs'], s['iters_per_epoch'])) * s['rounds']


def _sync_events(s):
    '''HO-SFL ClientSync (Alg.3): a sampled client catches up whenever other
    iterations ran since its last turn.
      - one client per iteration (K = 1, clients take turns): every client's
        first batch of a round needs one, except client 0 in round 0:
        N*R - 1 (0 with a single client);
      - K > 1 (random sampling): replay the recorded sampling sequence
        `groups` with Alg.3's rule (missed = iterations since last turn).'''
    groups = s.get('groups')
    if groups:
        last, it, events = {}, 0, 0
        for S in groups:
            events += sum(1 for m in S if it - last.get(m, 0) > 0)
            it += 1
            for m in S:
                last[m] = it
        return events
    n = s['num_clients']
    return 0 if n < 2 else n * s['rounds'] - 1


# -- paper-labelled rows ---------------------------------------------------------
# (id, what is sent, paper reference, ledger key(s), expected-count fn,
#  table column it lands in)
PAPER_COMPONENTS = {
    'cse_fsl': {
        'paper': 'CSE-FSL, Mu & Shen, arXiv:2302.05599',
        'rows': [
            ('C1', 'Smashed activations z_f, client -> server',
             'Eq.(8), Fig.2 (p.3-4): last batch of each h-batch window (m = h); N*R*floor(K/h)',
             ('cut.act_up',), _uploads_every_h, 'Cut'),
            ('C2', 'Labels y for each uploaded batch, client -> server',
             'Step 2 (p.3): "uploads the smashed data and the labels"; N*R*floor(K/h)',
             ('cut.labels_up',), _uploads_every_h, 'Cut'),
            ('C3', 'Gradient at the cut, server -> client',
             'p.3: never sent; client trains on its local aux loss',
             ('cut.grad_down',), _never, 'Cut'),
            ('W1', 'Client model x_c upload (for FedAvg)',
             'Step 4, Eq.(9) (p.4): every round; N*R',
             ('weights.client_up',), _per_client_per_round, 'Weights'),
            ('W2', 'Averaged client model x_c download',
             'Step 1 (p.3): start of every round; N*R',
             ('weights.client_down',), _per_client_per_round, 'Weights'),
            ('W3', 'Aux model a_c upload (for FedAvg)',
             'Step 4, Eq.(9) (p.4): aux is averaged every round; N*R',
             ('weights.aux_up',), _per_client_per_round, 'Weights'),
            ('W4', 'Averaged aux model a_c download',
             'Step 1 (p.3): start of every round; N*R',
             ('weights.aux_down',), _per_client_per_round, 'Weights'),
            ('W5', f'{SERVER_FEDAVG_NAME} (per-client x_s copies)',
             'p.3: "keep only a single server-side model" -> none',
             ('weights.server_up', 'weights.server_down'), _never, 'Weights'),
        ],
    },
    'fsl_sage': {
        'paper': 'FSL-SAGE, Nair et al., arXiv:2505.23182',
        'rows': [
            ('C1', 'Smashed activations z_f, client -> server',
             'Alg.1 l.11-12 / Alg.3 l.3: k in [K], k = 0 mod K/Q (K/Q = h); N*R*floor(K/h)',
             ('cut.act_up',), _uploads_every_h, 'Cut'),
            ('C2', 'Labels y for each uploaded batch, client -> server',
             'Alg.3 l.3-4: server receives (z_f, y); N*R*floor(K/h)',
             ('cut.labels_up',), _uploads_every_h, 'Cut'),
            ('C3', 'Gradient at the cut, server -> client',
             'Alg.3 l.11-12: true grads used only on the server -> never sent',
             ('cut.grad_down',), _never, 'Cut'),
            ('W1', 'Client model x_c upload (for FedAvg)',
             'Alg.2 l.6: every round; N*R',
             ('weights.client_up',), _per_client_per_round, 'Weights'),
            ('W2', 'Client model x_c download (initial + averaged)',
             'Alg.2 l.4 (x_c^0) + l.8 (after every round); N*(R+1)',
             ('weights.client_down',), _initial_plus_per_round, 'Weights'),
            ('W3', 'Aux model x_a upload',
             'Alg.2: aux models are never averaged -> never sent up',
             ('weights.aux_up',), _never, 'Weights'),
            ('W4', 'Aligned aux model x_a download, server -> client i',
             'Alg.1 l.3-4, Fig.1: start of every round t = 0 mod l; N*ceil(R/l)',
             ('weights.aux_down',), _aux_down_every_l, 'Weights'),
            ('W5', f'{SERVER_FEDAVG_NAME} (per-client x_s copies)',
             'p.8: "a single server-side model is maintained" -> none',
             ('weights.server_up', 'weights.server_down'), _never, 'Weights'),
        ],
    },
    'fedsplitx': {
        'paper': 'FedSplitX, Shin et al., arXiv:2310.14579 (reimplementation, no public code)',
        'rows': [
            ('C1', 'Smashed data of ALL the client\'s images, one upload, client -> server',
             'Alg.1 L7 / L18 GetSmashedData: once per sampled client per round; S x R',
             ('cut.act_up',), _sampled_per_round, 'Cut'),
            ('C2', 'Labels of all the client\'s images, with the smashed data',
             'Alg.1 L18: "send s^c_k and y_k to the server"; S x R',
             ('cut.labels_up',), _sampled_per_round, 'Cut'),
            ('C3', 'Gradient at the cut, server -> client',
             'p.4, Fig.1: clients train on their own aux losses -> never sent',
             ('cut.grad_down',), _never, 'Cut'),
            ('W1', 'Client model w^c upload (for heteroavg)',
             'Alg.1 L12: once per sampled client per round; S x R',
             ('weights.client_up',), _sampled_per_round, 'Weights'),
            ('W2', 'Global client model w^c download',
             'Alg.1 L5 (printed w^s[:d_k], a typo for w^c): start of every round; S x R',
             ('weights.client_down',), _sampled_per_round, 'Weights'),
            ('W3', 'Client aux networks a_[1..d_k] upload',
             'NOT SPECIFIED: averaged with the client model (L12); S x R',
             ('weights.aux_up',), _sampled_per_round, 'Weights'),
            ('W4', 'Global client aux networks download',
             'NOT SPECIFIED: sent with the client model (L5); S x R',
             ('weights.aux_down',), _sampled_per_round, 'Weights'),
            ('W5', f'{SERVER_FEDAVG_NAME} (per-client w^s copies)',
             'Sec. 2.3: averaged at the main server, which holds every copy -> no network traffic',
             ('weights.server_up', 'weights.server_down'), _never, 'Weights'),
        ],
    },
    'han_locloss': {
        'paper': 'Han et al., locally generated losses, FL-ICML 2021 (reimplementation, no public code)',
        'rows': [
            ('C1', 'Activations g_{w_C,k}(x) of each minibatch, client -> main server',
             'Sec. 3.2 Step 2, p.3: "uploads g(x) ... for all x in D~_k"; N x R x batches per round',
             ('cut.act_up',), _every_batch, 'Cut'),
            ('C2', 'Labels y with each minibatch, client -> main server',
             'Fig. 1(c), p.2: "(Activation, Label)"; the server needs them for its loss l(g(x); w_S) (Eq. 2 / 5); N x R x batches per round',
             ('cut.labels_up',), _every_batch, 'Cut'),
            ('C3', 'Gradient at the cut, main server -> client',
             'p.6: "the downlink communication for transmitting the backpropagated signals is not required" -> never sent',
             ('cut.grad_down',), _never, 'Cut'),
            ('W1', 'Client model w_C,k upload (for FedAvg)',
             'Step 3b, p.3: fed server aggregates w_C = 1/K sum w_C,k; N x R',
             ('weights.client_up',), _per_client_per_round, 'Weights'),
            ('W2', 'Global client model w_C download',
             'Step 1, p.3: each client downloads w_C^t; N x R',
             ('weights.client_down',), _per_client_per_round, 'Weights'),
            ('W3', 'Aux network a_C,k upload (for FedAvg)',
             'Step 3b, p.3: a_C = 1/K sum a_C,k (left out of Table 1 as |a| << |w|; charged anyway); N x R',
             ('weights.aux_up',), _per_client_per_round, 'Weights'),
            ('W4', 'Global aux network a_C download',
             'Step 1, p.3: each client downloads a_C^t; N x R',
             ('weights.aux_down',), _per_client_per_round, 'Weights'),
            ('W5', f'{SERVER_FEDAVG_NAME} (per-client w_S,k copies)',
             'Step 4b, p.4: w_S = 1/K sum w_S,k on the main server, which holds every copy -> no network traffic',
             ('weights.server_up', 'weights.server_down'), _never, 'Weights'),
        ],
    },
    'dsl_aux': {
        'paper': 'DSL-Aux, Zihad, Owino, Tang & Huang, arXiv:2601.19261v2 (reimplementation, no public code)',
        'rows': [
            ('C1', 'Cut activations z of each mini-batch, client -> server',
             'Alg.1 L8, p.3: "Send {z_i} to server"; N x R x batches per round',
             ('cut.act_up',), _every_batch, 'Cut'),
            ('C2', 'Labels y with each mini-batch, client -> server',
             'Alg.1 L15-18: the server computes L with y_i; footnote 1, p.1 (labels shared in SL); not counted in Fig. 5; N x R x batches per round',
             ('cut.labels_up',), _every_batch, 'Cut'),
            ('C3', 'Gradient dL/dz at the cut, server -> client',
             'Sec. III-B, p.3: "this gradient is not transmitted to the client"; lambda = 0, Sec. III-C -> never sent',
             ('cut.grad_down',), _never, 'Cut'),
            ('W1', 'Shared client model M_b + aux head C_a, client i -> client i+1 (relay)',
             'NOT SPECIFIED (paper gives no protocol for N = 5/10); sequential relay as in the co-author\'s script; N x R handovers (0 if N = 1)',
             ('weights.client_relay',), _relay_handovers, 'Weights'),
            ('W2', 'FedAvg of client / aux / server models',
             'No aggregation anywhere in the paper -> never sent',
             ('weights.client_up', 'weights.client_down', 'weights.aux_up',
              'weights.aux_down', 'weights.server_up', 'weights.server_down'),
             _never, 'Weights'),
        ],
    },
    'mu_splitfed': {
        'paper': 'MU-SplitFed, Liang et al., arXiv:2510.21155 (vision reimplementation)',
        'rows': [
            ('C1', 'Activations h, h+, h-, client -> server',
             'Eq.(4), Alg.1 L5: 3 per client batch (clean + two perturbed); 3 x N x R x batches per round',
             ('cut.act_up',), lambda s: 3 * _every_batch(s), 'Cut'),
            ('C2', 'Labels y with each client batch, client -> server',
             'p.3: the Split Server holds the label and computes the loss; N x R x batches per round',
             ('cut.labels_up',), _every_batch, 'Cut'),
            ('C3', 'Gradient at the cut, server -> client',
             'zeroth-order on both sides: never sent',
             ('cut.grad_down',), _never, 'Cut'),
            ('C4', 'Loss-difference scalar delta, server -> client',
             'Eq.(6), Alg.1 L9: one per client batch; N x R x batches per round',
             ('cut.scalar_down',), _every_batch, 'Cut'),
            ('W1', 'Client model x_c upload (for aggregation)',
             'Alg.1 L11, Eq.(7): after every client batch; N x R x batches per round',
             ('weights.client_up',), _every_batch, 'Weights'),
            ('W2', 'Global client model x_c download (pull)',
             'Alg.1 L3: before every client batch; N x R x batches per round',
             ('weights.client_down',), _every_batch, 'Weights'),
            ('W5', f'{SERVER_FEDAVG_NAME} (per-client x_s copies)',
             'Eq.(7), Fig.1: averaged inside the Split Server -> no network traffic',
             ('weights.server_up', 'weights.server_down'), _never, 'Weights'),
        ],
    },
    'ho_sfl': {
        'paper': 'HO-SFL, arXiv:2603.14773',
        'rows': [
            ('C1', 'Smashed activations z, client -> server',
             'Alg.1 L10: every client batch; N x R x batches per round',
             ('cut.act_up',), _every_batch, 'Cut'),
            ('C2', 'Labels y with each activation, client -> server',
             'Alg.1 L10, p.4: "transmits z and label y"; N x R x batches per round',
             ('cut.labels_up',), _every_batch, 'Cut'),
            ('C3', 'Activation gradient lambda, server -> client',
             'Alg.1 L19, Eq.(13): every client batch; N x R x batches per round',
             ('cut.grad_down',), _every_batch, 'Cut'),
            ('W1', 'Client model x_c upload',
             'p.5-6, Table 4: dimension-free -> never',
             ('weights.client_up',), _never, 'Weights'),
            ('W2', 'Client model x_c download',
             'p.5-6, Table 4: dimension-free -> never',
             ('weights.client_down',), _never, 'Weights'),
            ('Z1', 'P projection scalars, client -> server',
             'Alg.1 L23, Eq.(17): every client batch, P x 4 B; N x R x batches per round',
             ('weights.zo_scalars_up',), _every_batch, 'Weights'),
            ('Z2', 'P seeds, server -> client',
             'Alg.1 L4: every client batch, P x 4 B; N x R x batches per round',
             ('weights.zo_seeds_down',), _every_batch, 'Weights'),
            ('Z3', 'P averaged scalars, server -> client',
             'Alg.1 L26, Eq.(18): every client batch, P x 4 B; N x R x batches per round',
             ('weights.zo_scalars_down',), _every_batch, 'Weights'),
            ('Z4', 'Catch-up seeds + scalars for missed iterations',
             'Alg.3 L3: whenever a sampled client missed iterations; replayed from the sampling sequence (K = 1: N*R - 1)',
             ('weights.zo_sync_down',), _sync_events, 'Weights'),
            ('W5', f'{SERVER_FEDAVG_NAME} (per-client x_s copies)',
             'Eq.(14), Alg.1 L18: one server model -> none',
             ('weights.server_up', 'weights.server_down'), _never, 'Weights'),
        ],
    },
}


# ------------------------------------------------------------------------------
def build_breakdown(algo_name, schedule, snapshot, totals, memory_metrics, extra=None):
    '''Pure-data breakdown (JSON-serialisable) for one run.

    snapshot       -- CommLedger.snapshot() at the end of the run
    totals         -- {'cut': bytes, 'weights': bytes, 'total': bytes}
    memory_metrics -- FLAlgorithm.memory_report()
    '''
    spec = PAPER_COMPONENTS.get(algo_name)
    rows, covered = [], set()

    if spec is not None:
        for rid, what, ref, keys, expect_fn, column in spec['rows']:
            nbytes = sum(snapshot.get(k, 0.0) for k in keys)
            count = sum(snapshot.get(f'count.{k}', 0) for k in keys)
            expected = expect_fn(schedule)
            covered.update(keys)
            rows.append({
                'id': rid, 'item': what, 'paper_ref': ref, 'column': column,
                'ledger_keys': list(keys), 'count': count,
                'expected_count': expected,
                'mib_per_transfer': (nbytes / count / MB) if count else 0.0,
                'mib': nbytes / MB, 'ok': count == expected,
            })

    # anything the ledger charged that no paper row explains -- always a ✗
    # for a paper-labelled method, plain listing for the others
    for key, nbytes in snapshot.items():
        if key.startswith('count.') or key in covered or not nbytes:
            continue
        count = snapshot.get(f'count.{key}', 0)
        rows.append({
            'id': '?', 'item': f'{key} (not in the paper protocol)'
            if spec else key,
            'paper_ref': '' , 'column': 'Cut' if key.startswith('cut.')
            else 'Weights', 'ledger_keys': [key], 'count': count,
            'expected_count': 0 if spec else None,
            'mib_per_transfer': (nbytes / count / MB) if count else 0.0,
            'mib': nbytes / MB, 'ok': (False if spec else None),
        })

    server_fedavg = (snapshot.get('weights.server_up', 0.0)
                     + snapshot.get('weights.server_down', 0.0)) / MB
    cut_sum = sum(r['mib'] for r in rows if r['column'] == 'Cut')
    w_sum = sum(r['mib'] for r in rows if r['column'] == 'Weights')

    mm = memory_metrics
    client_lines = mm.get('client_mem_components', [])
    server_lines = mm.get('server_mem_components', [])

    return {
        'algorithm': algo_name,
        'paper': spec['paper'] if spec else None,
        'schedule': schedule,
        'comm_rows': rows,
        'comm_totals_mib': {
            'cut': totals['cut'] / MB, 'weights': totals['weights'] / MB,
            'server_model_fedavg': server_fedavg, 'total': totals['total'] / MB,
            'cut_rows_sum': cut_sum, 'weights_rows_sum': w_sum,
        },
        'server_model_fedavg_how': SERVER_FEDAVG_HOW,
        # optional method-specific table (FLAlgorithm.extra_report), e.g.
        # FedSplitX's per-depth-level results; None for every other run
        'extra': extra,
        'memory': {
            'client_lines': client_lines,
            'client_index': mm.get('client_mem_components_client'),
            'client_lines_sum': sum(l['mb'] for l in client_lines),
            'client_total': mm.get('peak_client_mem_mb'),
            'held_across_cut': mm.get('client_mem_held_across_cut_mb'),
            'server_lines': server_lines,
            'server_lines_sum': sum(l['mb'] for l in server_lines),
            'server_total': mm.get('peak_server_mem_mb'),
            'server_extra_lines': mm.get('server_mem_extra_components', []),
            'system_peak_live': mm.get('peak_system_live_mb'),
            'system_peak_with_static': mm.get('peak_system_mem_mb'),
        },
    }


# ------------------------------------------------------------------------------
def _tick(ok):
    return '' if ok is None else ('✓' if ok else '✗')


def _same(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol * max(1, abs(b))


def render(bd):
    '''Human-readable markdown for one run's breakdown.'''
    s = bd['schedule']
    out = []
    title = bd['algorithm'] + (f"  —  {bd['paper']}" if bd['paper'] else '')
    out.append(f"## Breakdown: {title}")
    out.append(
        f"N = {s['num_clients']} clients, R = {s['rounds']} rounds, "
        f"local iters/round = {[e * it for e, it in zip(s['epochs'], s['iters_per_epoch'])]}, "
        f"h = {s.get('h')}, l = {s.get('l')}, P = {s.get('P')}, K = {s.get('K')}, tau = {s.get('tau')}, S = {s.get('S')} clients trained per round.  Units: MiB (= table 'MB')."
    )
    out.append('')
    out.append('### Communication')
    out.append('✓ = the run\'s count equals the count derived from the paper\'s pseudocode '
               '(formula and line in the Paper column).')
    out.append('')
    out.append('| # | What is sent | Paper | Column | Count | Paper count | MiB / transfer | MiB | |')
    out.append('|---|---|---|---|---:|---:|---:|---:|---|')
    for r in bd['comm_rows']:
        exp = '' if r['expected_count'] is None else r['expected_count']
        out.append(
            f"| {r['id']} | {r['item']} | {r['paper_ref']} | {r['column']} | "
            f"{r['count']} | {exp} | {r['mib_per_transfer']:.4f} | "
            f"{r['mib']:.2f} | {_tick(r['ok'])} |"
        )
    t = bd['comm_totals_mib']
    out.append('')
    out.append(f"- **Cut** = {t['cut']:.2f} MiB  (rows sum {t['cut_rows_sum']:.2f} {_tick(_same(t['cut_rows_sum'], t['cut']))})")
    out.append(f"- **Weights** = {t['weights']:.2f} MiB  (rows sum {t['weights_rows_sum']:.2f} {_tick(_same(t['weights_rows_sum'], t['weights']))})")
    out.append(f"  - of that, **{SERVER_FEDAVG_NAME}** = {t['server_model_fedavg']:.2f} MiB")
    out.append(f"- **Total** = Cut + Weights = {t['total']:.2f} MiB")
    if t['total']:
        out.append(f"- Cut share = {100 * t['cut'] / t['total']:.0f}%")
    out.append('')
    out.append(f"*{SERVER_FEDAVG_NAME}:* {bd['server_model_fedavg_how']}")

    m = bd['memory']
    out.append('')
    out.append(f"### Memory — client (worst client = {m['client_index']})")
    out.append(_mem_table(m['client_lines']))
    out.append(f"\n- **Client total** = {_f(m['client_total'])} MiB  (lines sum {_f(m['client_lines_sum'])} {_tick(_same(m['client_lines_sum'], m['client_total']))})")
    out.append(f"- **Held-across-cut** = {_f(m['held_across_cut'])} MiB: client autograd graph still alive while the server works (a stall), already inside the working-memory line")
    out.append('')
    out.append('### Memory — server')
    out.append(_mem_table(m['server_lines']))
    out.append(f"\n- **Server total (table value)** = {_f(m['server_total'])} MiB  (lines sum {_f(m['server_lines_sum'])} {_tick(_same(m['server_lines_sum'], m['server_total']))})")
    if m['server_extra_lines']:
        out.append('- Also kept on the server by the protocol, **not** in the Server total (table value):')
        for l in m['server_extra_lines']:
            out.append(f"  - {l['item']}: {l['mb']:.2f} MiB  ({l['note']})")
        full = (m['server_total'] or 0) + sum(l['mb'] for l in m['server_extra_lines'])
        out.append(f"- **Total server memory incl. all clients' state** = {full:.2f} MiB "
                   f"(Server total + lines above; the table uses the per-device Server total)")
    out.append('')
    out.append(f"- **System peak** (live bytes, both sides at one instant) = {_f(m['system_peak_live'])} MiB; "
               f"with static model/optimizer bytes = {_f(m['system_peak_with_static'])} MiB")
    ex = bd.get('extra')
    if ex:
        out.append('')
        out.append(f"### {ex['title']}")
        out.append('| ' + ' | '.join(ex['columns']) + ' |')
        out.append('|' + '---|' * len(ex['columns']))
        for row in ex['rows']:
            out.append('| ' + ' | '.join(str(c) for c in row) + ' |')
        if ex.get('note'):
            out.append(f"\n- {ex['note']}")
    return '\n'.join(out)


def _f(v):
    return 'n/a' if v is None else f'{v:.2f}'


def _mem_table(lines):
    rows = ['| Item | params+buffers | grads | optimizer | MiB |',
            '|---|---:|---:|---:|---:|']
    for l in lines:
        if 'params_mb' in l:
            rows.append(f"| {l['item']} | {l['params_mb']:.2f} | {l['grads_mb']:.2f} | "
                        f"{l['optim_mb']:.2f} | {l['mb']:.2f} |")
        else:
            act = l.get('of_which_activations_mb')
            note = f" (autograd activations at their own peak: {act:.2f})" if act is not None else ''
            rows.append(f"| {l['item']}{note} | | | | {l['mb']:.2f} |")
    return '\n'.join(rows)


def render_side_by_side(bds):
    '''Compact comparison of several runs' paper rows (e.g. CSE-FSL vs FSL-SAGE).'''
    names = [b['algorithm'] for b in bds]
    ids = []
    for b in bds:
        for r in b['comm_rows']:
            if r['id'] not in ids:
                ids.append(r['id'])
    out = ['## Side by side (MiB)', '',
           '| # | ' + ' | '.join(names) + ' |',
           '|---|' + '---:|' * len(names)]
    for rid in ids:
        cells = []
        for b in bds:
            r = next((r for r in b['comm_rows'] if r['id'] == rid), None)
            cells.append('' if r is None else f"{r['mib']:.2f} ({r['count']}x)")
        label = next(r['item'] for b in bds for r in b['comm_rows'] if r['id'] == rid)
        out.append(f"| {rid} {label} | " + ' | '.join(cells) + ' |')
    for key, label in (('cut', 'Cut'), ('weights', 'Weights'),
                       ('server_model_fedavg', SERVER_FEDAVG_NAME),
                       ('total', 'Total')):
        out.append(f"| **{label}** | " + ' | '.join(
            f"{b['comm_totals_mib'][key]:.2f}" for b in bds) + ' |')
    for key, label in (('client_total', 'Client mem'),
                       ('held_across_cut', 'Held-across-cut'),
                       ('server_total', 'Server mem'),
                       ('system_peak_live', 'System peak')):
        out.append(f"| **{label}** | " + ' | '.join(
            _f(b['memory'][key]) for b in bds) + ' |')
    return '\n'.join(out)
