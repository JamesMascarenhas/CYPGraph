#!/usr/bin/env python3
# the checkpoint readout only shows that the head's weights on the injected block point
# toward the truth, which is not the same as the block changing any prediction, so this
# measures the behavioural version instead
#
# it loads a trained checkpoint, scores the test set as trained, then scores it again with
# the cyp_probs rows permuted among drugs, and reports how far the predictions moved and
# in which direction
#
# the permutation goes on the checkpoint's own buffer rather than the npz on disk, because
# the buffer is the only record of what that run actually saw
#
# the per-pass prediction dumps are kept so pair_level.py can do the stratified direction
# test on them, which keeps one implementation of the strata logic instead of two

import argparse
import os
import numpy as np
import torch

from sklearn.metrics import f1_score, cohen_kappa_score

from load_data import DataLoader
from base_model import BaseModel


parser = argparse.ArgumentParser(description = "test-time ablation of the injected CYP block")
parser.add_argument('--task_dir', type = str, default = './')
parser.add_argument('--dataset', type = str, required = True)
parser.add_argument('--ckpt', type = str, required = True, help = 'checkpoint to load')
parser.add_argument('--cyp', type = str, required = True, help = 'only sizes the buffers, values come from the checkpoint')
parser.add_argument('--cyp_mode', type = str, default = 'pair', choices = ['pair', 'node', 'both'])
parser.add_argument('--cyp_standardize', action = 'store_true')
parser.add_argument('--cyp_mlp', action = 'store_true')
parser.add_argument('--seed', type = int, default = 1234, help = 'the run seed, only used to name the dump files')
parser.add_argument('--permSeed', type = int, default = 90001, help = 'base seed for the test-time permutations')
parser.add_argument('--nPerm', type = int, default = 3)
parser.add_argument('--gpu', type = int, default = 0)
parser.add_argument('--dumpRoot', type = str, default = '/content/drive/MyDrive/cisc839-project/results/ablation')
parser.add_argument('--out', type = str, default = '', help = 'optional path for a summary txt')


# mirrors the hyperparameter block inside evaluate.py because the head and embedding sizes
# have to match the checkpoint exactly or load_state_dict will refuse it
def applyDatasetDefaults(args):
    if args.dataset.startswith('S1'):
        args.lr = 0.003
        args.lamb = 0.00000001
        args.weight = 0.0
        args.length = 3
        args.n_batch = 32
        args.n_dim = 64
        args.feat = 'M'
    elif args.dataset.startswith('S2'):
        args.lr = 0.003
        args.lamb = 0.0001
        args.weight = 0.0
        args.length = 3
        args.n_batch = 32
        args.n_dim = 32
        args.feat = 'M'
    elif args.dataset.startswith('S0'):
        args.lr = 0.003
        args.lamb = 0.00000001
        args.weight = 0.0
        args.length = 3
        args.n_batch = 64
        args.n_dim = 32
        args.feat = 'E'
    else:
        raise SystemExit('unrecognized dataset prefix: %s' % args.dataset)


# reuses the patched dump path rather than reimplementing the batching loop, so the
# predictions here come from exactly the code that produced every other dump in the project
def scoreOnce(model, testPos, tKG, tag, args):
    model.evaluate(testPos, None, tKG, dump_tag = tag)
    fileName = '%s_s%s_%s.csv' % (args.dataset, args.seed, tag)
    path = os.path.join(args.dump_pred, fileName)
    table = np.loadtxt(path, delimiter = ',', skiprows = 1, dtype = np.int64)
    return table


def summarize(label, pred):
    present = np.unique(label)
    out = {}
    out['macroF1Fixed'] = float(f1_score(label, pred, average = 'macro', zero_division = 0, labels = present))
    out['accuracy'] = float((pred == label).mean())
    out['kappa'] = float(cohen_kappa_score(label, pred))
    out['nPresent'] = int(len(present))
    return out


# whether a flip went toward the truth or away from it, which is the part that says the
# real arrangement is doing something rather than merely perturbing the logits
def flipDirection(label, predFrom, predTo):
    moved = predFrom != predTo
    out = {}
    out['moved'] = int(moved.sum())
    out['rightToWrong'] = int(((predFrom == label) & (predTo != label)).sum())
    out['wrongToRight'] = int(((predFrom != label) & (predTo == label)).sum())
    out['wrongToWrong'] = int((moved & (predFrom != label) & (predTo != label)).sum())
    return out


if __name__ == '__main__':
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)

    applyDatasetDefaults(args)

    # the model code reads all of these off args, and none of them is set by this parser
    args.load_model = False
    args.adversarial = False
    args.cyp_shuffle = False
    args.cyp_seed = 1234
    args.test_batch_size = 16
    args.out_file_info = ''

    # one folder per checkpoint, because the dump filename carries only the dataset and the
    # seed and two checkpoints at the same seed would otherwise overwrite each other
    ckptName = os.path.basename(args.ckpt)
    if ckptName.endswith('.pt'):
        ckptName = ckptName[:-3]
    args.dump_pred = os.path.join(args.dumpRoot, ckptName)
    os.makedirs(args.dump_pred, exist_ok = True)

    dataloader = DataLoader(args)
    args.all_ent = dataloader.all_ent
    args.all_rel = dataloader.all_rel
    args.eval_rel = dataloader.eval_rel
    tKG = dataloader.tKG
    testPos = torch.LongTensor(dataloader.triplets['test']).cuda()

    model = BaseModel(dataloader.eval_ent, dataloader.eval_rel, args)

    stateDict = torch.load(args.ckpt, map_location = 'cuda:%d' % args.gpu)
    model.model.load_state_dict(stateDict)
    print('[abl] loaded %s' % args.ckpt)

    if not hasattr(model.model, 'cyp_probs'):
        raise SystemExit('this checkpoint has no cyp_probs buffer, so there is nothing to ablate')

    # the npz is only here to say how many leading rows are drugs, the rest of cyp_probs is
    # zero padding over non-drug entities and has to stay where it is
    npz = np.load(args.cyp, allow_pickle = True)
    diskProbs = np.nan_to_num(npz['probs'].astype('float32'), nan = 0.0)
    nDrug = diskProbs.shape[0]

    original = model.model.cyp_probs.detach().clone()
    padMass = float(original[nDrug:].abs().sum().item())
    if padMass != 0.0:
        raise SystemExit('rows past %d are not zero padding, refusing to permute blindly' % nDrug)

    # says which matrix this checkpoint actually carries, since a shuffled run stores its
    # permuted copy and would otherwise look identical to a real one
    onDisk = torch.from_numpy(diskProbs).to(original.device)
    maxDiff = float((original[:nDrug] - onDisk).abs().max().item())
    sortedMatch = bool(torch.allclose(torch.sort(original[:nDrug].sum(dim = 1)).values,
                                      torch.sort(onDisk.sum(dim = 1)).values, atol = 1e-5))
    if maxDiff < 1e-6:
        provenance = 'holds the matrix in %s unpermuted' % os.path.basename(args.cyp)
    elif sortedMatch:
        provenance = 'holds a ROW PERMUTATION of %s, so this is a shuffled run' % os.path.basename(args.cyp)
    else:
        provenance = 'holds a different matrix from %s, max abs diff %.6f' % (os.path.basename(args.cyp), maxDiff)
    print('[abl] checkpoint %s' % provenance)

    baseTable = scoreOnce(model, testPos, tKG, 'ablOrig', args)
    label = baseTable[:, 2]
    origPred = baseTable[:, 3]
    print('[abl] original pass done over %d test pairs' % len(label))

    permTags = []
    permPreds = {}
    permIndex = 0
    while permIndex < args.nPerm:
        rng = np.random.default_rng(args.permSeed + permIndex)
        order = rng.permutation(nDrug)
        shuffledBuffer = original.clone()
        shuffledBuffer[:nDrug] = original[torch.from_numpy(order).to(original.device)]
        model.model.cyp_probs.copy_(shuffledBuffer)

        tag = 'ablPerm%d' % permIndex
        table = scoreOnce(model, testPos, tKG, tag, args)
        if not np.array_equal(table[:, 2], label):
            raise SystemExit('pair order changed between passes, the comparison would be meaningless')
        permTags.append(tag)
        permPreds[tag] = table[:, 3]
        print('[abl] permutation %d done' % permIndex)
        permIndex += 1

    model.model.cyp_probs.copy_(original)

    lines = []
    lines.append('test-time ablation of the injected CYP block')
    lines.append('checkpoint      %s' % args.ckpt)
    lines.append('provenance      %s' % provenance)
    lines.append('dataset         %s' % args.dataset)
    lines.append('test pairs      %d' % len(label))
    lines.append('permutations    %d, base seed %d' % (args.nPerm, args.permSeed))
    lines.append('dumps           %s' % args.dump_pred)
    lines.append('')

    origStats = summarize(label, origPred)
    lines.append('metrics, original pass as trained')
    lines.append('  macroF1fixed %.4f  accuracy %.4f  kappa %.4f  (%d classes present)'
                 % (origStats['macroF1Fixed'], origStats['accuracy'], origStats['kappa'], origStats['nPresent']))
    lines.append('')

    # the measurement that matters, since destroying a feature the head really uses should
    # cost accuracy rather than merely move predictions around
    permF1 = []
    permAcc = []
    permKap = []
    lines.append('metrics under permutation')
    for tag in permTags:
        stats = summarize(label, permPreds[tag])
        permF1.append(stats['macroF1Fixed'])
        permAcc.append(stats['accuracy'])
        permKap.append(stats['kappa'])
        lines.append('  %-10s macroF1fixed %.4f  accuracy %.4f  kappa %.4f'
                     % (tag, stats['macroF1Fixed'], stats['accuracy'], stats['kappa']))
    lines.append('  %-10s macroF1fixed %.4f  accuracy %.4f  kappa %.4f'
                 % ('mean', float(np.mean(permF1)), float(np.mean(permAcc)), float(np.mean(permKap))))
    lines.append('  %-10s macroF1fixed %.4f  accuracy %.4f  kappa %.4f'
                 % ('spread', float(np.ptp(permF1)), float(np.ptp(permAcc)), float(np.ptp(permKap))))
    lines.append('')
    lines.append('  cost of ablation, original minus permutation mean')
    lines.append('    macroF1fixed %+.4f   accuracy %+.4f   kappa %+.4f'
                 % (origStats['macroF1Fixed'] - float(np.mean(permF1)),
                    origStats['accuracy'] - float(np.mean(permAcc)),
                    origStats['kappa'] - float(np.mean(permKap))))
    lines.append('  read this against the spread above, not against zero')
    lines.append('')

    lines.append('flips against the original pass, and where they went')
    for tag in permTags:
        moves = flipDirection(label, origPred, permPreds[tag])
        lines.append('  %-10s moved %6d of %d (%.2f%%)   rightToWrong %5d   wrongToRight %5d   wrongToWrong %5d'
                     % (tag, moves['moved'], len(label), 100.0 * moves['moved'] / len(label),
                        moves['rightToWrong'], moves['wrongToRight'], moves['wrongToWrong']))
    lines.append('  rightToWrong above wrongToRight is the directional claim, the raw count alone is not')
    lines.append('')

    # a sensitivity check only, how much any change to this block moves predictions at all
    # it does NOT say whether the real arrangement is special, since two permuted copies
    # differ from each other for the same reason either differs from the original
    lines.append('flips between permutations, sensitivity of the block only')
    outerIndex = 0
    while outerIndex < len(permTags):
        innerIndex = outerIndex + 1
        while innerIndex < len(permTags):
            tagA = permTags[outerIndex]
            tagB = permTags[innerIndex]
            moved = int((permPreds[tagA] != permPreds[tagB]).sum())
            lines.append('  %-18s moved %6d of %d (%.2f%%)'
                         % (tagA + ' vs ' + tagB, moved, len(label), 100.0 * moved / len(label)))
            innerIndex += 1
        outerIndex += 1
    lines.append('')
    lines.append('stratified direction test on these dumps is pair_level.py --ablation %s' % args.dump_pred)

    text = '\n'.join(lines)
    print()
    print(text)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok = True)
        open(args.out, 'w').write(text + '\n')
        print('\n[abl] wrote %s' % args.out)
