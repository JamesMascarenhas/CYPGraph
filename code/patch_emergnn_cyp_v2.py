#!/usr/bin/env python3
"""
Version 2. Patches the EmerGNN DrugBank reference implementation to accept the CYP
feature matrix from build_cyp_features.py, with selectable injection point,
optional standardisation, an optional nonlinear head, and per-pair prediction
dumping.

Run from inside DDI-Bench/DDI_Ben/EmerGNN/DrugBank, or pass --repo.

  python patch_emergnn_cyp.py
  python patch_emergnn_cyp.py --revert

New arguments it adds to evaluate.py:

  --cyp PATH          cyp_probs.npz; empty disables all CYP behaviour
  --cyp_mode M        pair (default) | node | both
  --cyp_standardize   z-score the injected features
  --cyp_mlp           replace the linear output head with Linear-ReLU-Dropout-Linear
  --cyp_shuffle       permute CYP profiles across drugs (the capacity control)
  --cyp_seed N        seed for that permutation (default 1234)
  --dump_pred DIR     write per-pair test predictions to DIR each evaluation

Injection points.

  pair   The directional product feature enters the 2*n_dim drug-pair vector
         immediately before the output layer:
             fwd[E] = P(head inhibits E) * P(tail is substrate of E)
             rev[E] = P(tail inhibits E) * P(head is substrate of E)
         Five enzymes carry both roles, so this is 10 dimensions. The graph
         never sees it and only the output layer has access to it.

  node   The 11 raw per-drug probabilities are concatenated onto the
         1024-dimensional Morgan fingerprint that initialises each query
         drug's node embedding, so Went projects them and they propagate
         through all L layers. The network then learns its own combination
         rather than receiving a fixed product. Verified safe: the Morgan
         matrix in DB_molecular_feats.pkl is 1710x1024 with row i equal to
         node id i, matching the row order of cyp_probs.npz.

  both   Node-level profiles and the pair-level product together.

With --cyp absent the patched code is bit-identical in behaviour to the
original: both dims are zero, Went keeps its 1024 input, the output head
stays a single Linear, and no concatenation happens. Baseline and augmented
conditions therefore differ by one flag on one source tree.

Not supported: --cyp together with --adversarial, which sizes a RandomLayer
to 2*n_dim and would need widening too.
"""

import argparse
import os
import sys

MARKER = "_cyp_pair_feature"

# ----------------------------------------------------------------- evaluate.py

EV_ARGS_OLD = ("parser.add_argument('--adversarial_weight', type=float, default=1, "
               "help='the weight of adversarial loss in the total loss.')")

EV_ARGS_NEW = EV_ARGS_OLD + """
parser.add_argument('--cyp', type=str, default='', help='path to cyp_probs.npz; empty disables CYP features')
parser.add_argument('--cyp_mode', type=str, default='pair', choices=['pair', 'node', 'both'], help='where to inject')
parser.add_argument('--cyp_standardize', action='store_true', help='z-score the injected features')
parser.add_argument('--cyp_mlp', action='store_true', help='nonlinear output head instead of a single Linear')
parser.add_argument('--cyp_shuffle', action='store_true', help='permute CYP profiles across drugs (capacity control)')
parser.add_argument('--cyp_seed', type=int, default=1234, help='seed for the shuffled control')
parser.add_argument('--dump_pred', type=str, default='', help='directory for per-pair test predictions')"""

EV_CALL_OLD = ("                t_f1, t_acc, t_kap, t_per_class = model.evaluate(test_pos,"
               "  test_neg,  tKG)")
EV_CALL_NEW = ("                t_f1, t_acc, t_kap, t_per_class = model.evaluate(test_pos,"
               "  test_neg,  tKG, dump_tag='e%d' % (e+1))")

# ---------------------------------------------------------------- base_model.py

# base_model.py does not import os, and the prediction dump needs it.
BM_IMPORT_OLD = "import torch\nimport numpy as np"
BM_IMPORT_NEW = "import os\nimport torch\nimport numpy as np"

BM_SIG_OLD = "    def evaluate(self, test_pos, test_neg, KG):"
BM_SIG_NEW = "    def evaluate(self, test_pos, test_neg, KG, dump_tag=''):"

BM_DUMP_OLD = """        pred = np.argmax(rela_probs, axis=1)
        label = relas.data.cpu().numpy()
        accuracy = np.sum(pred == label) / len(pred)"""

BM_DUMP_NEW = """        pred = np.argmax(rela_probs, axis=1)
        label = relas.data.cpu().numpy()
        if dump_tag and getattr(self.args, 'dump_pred', ''):
            _d = self.args.dump_pred
            os.makedirs(_d, exist_ok=True)
            _fn = os.path.join(_d, '%s_s%s_%s.csv' % (self.args.dataset, self.args.seed, dump_tag))
            np.savetxt(_fn, np.stack([heads.data.cpu().numpy(),
                                      tails.data.cpu().numpy(),
                                      label, pred], axis=1),
                       fmt='%d', delimiter=',', header='head,tail,label,pred', comments='')
        accuracy = np.sum(pred == label) / len(pred)"""

# -------------------------------------------------------------------- models.py

MO_IMPORT_OLD = "import torch\nimport torch.nn as nn\nimport numpy as np"
MO_IMPORT_NEW = "import os\nimport torch\nimport torch.nn as nn\nimport numpy as np"

MO_INIT_OLD = """        if args.feat == 'E':
            self.ent_kg = nn.Embedding(eval_ent, args.n_dim)
            self.Wr = nn.Linear(4*args.n_dim, eval_rel)
        else:
            self.ent_kg = nn.Parameter(torch.FloatTensor(mfeat), requires_grad=False)
            self.Went = nn.Linear(1024, args.n_dim)
            self.Wr = nn.Linear(2*args.n_dim, eval_rel)"""

MO_INIT_NEW = """        self.cyp_pair_dim = 0
        self.cyp_node_dim = 0
        if args.feat != 'E':
            self._init_cyp(args)
        if args.feat == 'E':
            self.ent_kg = nn.Embedding(eval_ent, args.n_dim)
            self.Wr = nn.Linear(4*args.n_dim, eval_rel)
        else:
            if self.cyp_node_dim:
                mfeat = np.concatenate(
                    [mfeat, self.cyp_node_feat.numpy()[:mfeat.shape[0]]], axis=1)
            self.ent_kg = nn.Parameter(torch.FloatTensor(mfeat), requires_grad=False)
            self.Went = nn.Linear(mfeat.shape[1], args.n_dim)
            head_in = 2*args.n_dim + self.cyp_pair_dim
            if getattr(args, 'cyp_mlp', False):
                self.Wr = nn.Sequential(
                    nn.Linear(head_in, 2*args.n_dim), nn.ReLU(),
                    nn.Dropout(0.2), nn.Linear(2*args.n_dim, eval_rel))
            else:
                self.Wr = nn.Linear(head_in, eval_rel)"""

MO_METHODS = '''
    def _init_cyp(self, args):
        """Load cyp_probs.npz and set self.cyp_node_dim / self.cyp_pair_dim."""
        path = getattr(args, 'cyp', '')
        if not path:
            return
        if not os.path.exists(path):
            raise FileNotFoundError('--cyp given but not found: %s' % path)
        data = np.load(path, allow_pickle=True)
        probs = np.nan_to_num(data['probs'].astype('float32'), nan=0.0)
        cols = [str(c) for c in data['columns']]

        if getattr(args, 'cyp_shuffle', False):
            rng = np.random.default_rng(getattr(args, 'cyp_seed', 1234))
            probs = probs[rng.permutation(probs.shape[0])]
            print('[cyp] SHUFFLED CONTROL: profiles permuted across %d drugs' % probs.shape[0])

        mode = getattr(args, 'cyp_mode', 'pair')
        std = bool(getattr(args, 'cyp_standardize', False))

        enzymes = [e for e in sorted({c.split('|')[0] for c in cols})
                   if (e + '|inhibitor') in cols and (e + '|substrate') in cols]
        if not enzymes:
            raise ValueError('no enzyme in %s has both roles; columns: %s' % (path, cols))
        inh = [cols.index(e + '|inhibitor') for e in enzymes]
        sub = [cols.index(e + '|substrate') for e in enzymes]

        if mode in ('node', 'both'):
            node = probs.copy()
            if std:
                node = (node - node.mean(0, keepdims=True)) / np.maximum(
                    node.std(0, keepdims=True), 1e-6)
            self.register_buffer('cyp_node_feat', torch.from_numpy(
                np.ascontiguousarray(node, dtype='float32')))
            self.cyp_node_dim = node.shape[1]

        if mode in ('pair', 'both'):
            # index by entity id, so pad to the full entity count; non-drug
            # entities get zeros and never appear as a query head or tail
            n = min(probs.shape[0], args.all_ent)
            full = np.zeros((args.all_ent, probs.shape[1]), dtype='float32')
            full[:n] = probs[:n]
            self.register_buffer('cyp_probs', torch.from_numpy(full))
            self.register_buffer('cyp_inh', torch.LongTensor(inh))
            self.register_buffer('cyp_sub', torch.LongTensor(sub))
            self.cyp_pair_dim = 2 * len(enzymes)
            if std:
                # moments estimated from random ordered pairs; the training
                # triples are not available here and exact moments do not
                # matter, only putting the block on a comparable scale
                r = np.random.default_rng(0)
                a, b = r.integers(0, n, 300000), r.integers(0, n, 300000)
                f = np.hstack([probs[a][:, inh] * probs[b][:, sub],
                               probs[b][:, inh] * probs[a][:, sub]])
                mu = np.ascontiguousarray(f.mean(0), dtype='float32')
                sd = np.ascontiguousarray(np.maximum(f.std(0), 1e-6), dtype='float32')
            else:
                mu = np.zeros(2 * len(enzymes), dtype='float32')
                sd = np.ones(2 * len(enzymes), dtype='float32')
            self.register_buffer('cyp_pair_mu', torch.from_numpy(mu))
            self.register_buffer('cyp_pair_sd', torch.from_numpy(sd))

        self.cyp_enzymes = enzymes
        print('[cyp] %s | mode=%s standardize=%s mlp=%s | %d drugs x %d cols | '
              'enzymes %s | node_dim=%d pair_dim=%d'
              % (os.path.basename(path), mode, std,
                 bool(getattr(args, 'cyp_mlp', False)),
                 probs.shape[0], probs.shape[1], ','.join(enzymes),
                 self.cyp_node_dim, self.cyp_pair_dim))

    def _cyp_pair_feature(self, head, tail):
        """Directional pair feature, standardised if requested."""
        ph = self.cyp_probs[head]
        pt = self.cyp_probs[tail]
        fwd = ph[:, self.cyp_inh] * pt[:, self.cyp_sub]
        rev = pt[:, self.cyp_inh] * ph[:, self.cyp_sub]
        return (torch.cat([fwd, rev], dim=1) - self.cyp_pair_mu) / self.cyp_pair_sd

    def enc_ht(self, head, tail, KG, visualize=False):'''

MO_ENC_ANCHOR = "    def enc_ht(self, head, tail, KG, visualize=False):"

MO_RET_OLD = """        if self.args.feat == 'E':
            embeddings = torch.cat([head_embed, tail_embed, head_hid, tail_hid], dim=1)
        else:
            embeddings = torch.cat([head_hid, tail_hid], dim=1)
        return embeddings"""

MO_RET_NEW = """        if self.args.feat == 'E':
            embeddings = torch.cat([head_embed, tail_embed, head_hid, tail_hid], dim=1)
        else:
            embeddings = torch.cat([head_hid, tail_hid], dim=1)
        if self.cyp_pair_dim > 0:
            embeddings = torch.cat([embeddings, self._cyp_pair_feature(head, tail)], dim=1)
        return embeddings"""


def apply_once(text, old, new, label):
    n = text.count(old)
    if n != 1:
        raise SystemExit(
            "could not apply '%s': anchor found %d times, expected 1.\n"
            "The file is already modified or comes from a different revision "
            "of DDI-Bench. Run with --revert first, or re-clone." % (label, n))
    return text.replace(old, new)


def patch(repo):
    paths = {n: os.path.join(repo, n)
             for n in ('evaluate.py', 'base_model.py', 'models.py')}
    for p in paths.values():
        if not os.path.exists(p):
            raise SystemExit("not found: %s\nRun from DDI-Bench/DDI_Ben/EmerGNN/"
                             "DrugBank or pass --repo." % p)

    if MARKER in open(paths['models.py']).read():
        print("already patched, nothing to do")
        return

    ev = open(paths['evaluate.py']).read()
    ev = apply_once(ev, EV_ARGS_OLD, EV_ARGS_NEW, 'evaluate.py arguments')
    ev = apply_once(ev, EV_CALL_OLD, EV_CALL_NEW, 'evaluate.py test-eval call')

    bm = open(paths['base_model.py']).read()
    bm = apply_once(bm, BM_IMPORT_OLD, BM_IMPORT_NEW, 'base_model.py os import')
    bm = apply_once(bm, BM_SIG_OLD, BM_SIG_NEW, 'base_model.py evaluate signature')
    bm = apply_once(bm, BM_DUMP_OLD, BM_DUMP_NEW, 'base_model.py prediction dump')

    mo = open(paths['models.py']).read()
    mo = apply_once(mo, MO_IMPORT_OLD, MO_IMPORT_NEW, 'models.py imports')
    mo = apply_once(mo, MO_INIT_OLD, MO_INIT_NEW, 'models.py init block')
    mo = apply_once(mo, MO_ENC_ANCHOR, MO_METHODS, 'models.py CYP methods')
    mo = apply_once(mo, MO_RET_OLD, MO_RET_NEW, 'models.py pair concatenation')

    for name, text in (('evaluate.py', ev), ('base_model.py', bm), ('models.py', mo)):
        p = paths[name]
        open(p + '.orig', 'w').write(open(p).read())
        open(p, 'w').write(text)

    print("patched evaluate.py, base_model.py and models.py "
          "(originals saved as .orig)\n")
    print("cells, with NPZ and DUMP set to your paths:")
    print("  A  baseline          (no --cyp)")
    print("  B  --cyp=$NPZ --cyp_standardize")
    print("  C  --cyp=$NPZ --cyp_standardize --cyp_mlp")
    print("  D  --cyp=$NPZ --cyp_standardize --cyp_mode=node")
    print("  E  --cyp=$NPZ --cyp_standardize --cyp_mode=both --cyp_mlp")
    print("  shuffled control: add --cyp_shuffle to any of B-E")
    print("  predictions:      add --dump_pred=$DUMP")


def revert(repo):
    done = False
    for name in ('evaluate.py', 'base_model.py', 'models.py'):
        p = os.path.join(repo, name)
        if os.path.exists(p + '.orig'):
            open(p, 'w').write(open(p + '.orig').read())
            os.remove(p + '.orig')
            print('reverted', name)
            done = True
    if not done:
        print('no .orig files found, nothing to revert')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default='.', help='path to EmerGNN/DrugBank')
    ap.add_argument('--revert', action='store_true')
    a = ap.parse_args()
    revert(a.repo) if a.revert else patch(a.repo)
