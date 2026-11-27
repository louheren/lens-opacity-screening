"""Recompute study metrics from supplied anonymous scores, without images or weights.

Optional --bootstrap reproduces the original 10,000 stratified-image SLID
resamples and 2,000 participant resamples for each worker model.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import slid_bootstrap as boot

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('worker_core', ROOT / 'code/worker/training_core.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def threshold_metrics(y, p, threshold, operator):
    pred = (p >= threshold) if operator == '>=' else (p > threshold)
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tp = int(((y == 1) & pred).sum())
    return dict(threshold=threshold, operator=operator, tn=tn, fp=fp, fn=fn, tp=tp,
                sensitivity=tp/(tp+fn), specificity=tn/(tn+fp), accuracy=(tn+tp)/len(y),
                precision=tp/(tp+fp), f1=2*tp/(2*tp+fp+fn), auc=float(roc_auc_score(y, p)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/recomputed')
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((ROOT / 'settings.json').read_text(encoding='utf-8'))
    report = {'checks': [], 'bootstrap_recomputed': args.bootstrap}

    def check(name, passed):
        report['checks'].append({'name': name, 'passed': bool(passed)})
        if not passed:
            (out / 'verification_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            raise AssertionError(name)

    split = read(ROOT / 'data/worker/locked_split.csv')
    manifest = read(ROOT / 'data/worker/dataset_manifest.csv')
    seg = read(ROOT / 'data/worker/segmentation_status.csv')
    folds = read(ROOT / 'data/worker/development_folds.csv')
    check('raw sample: 231 participants and 936 photographs', len(split) == 936 and split.Participant_ID.nunique() == 231)
    check('manifest preserved', split.drop(columns='Split').equals(manifest))
    check('participants separated between development and holdout', split.groupby('Participant_ID').Split.nunique().max() == 1)
    check('unique image identifiers', not split.Image_ID.duplicated().any() and not seg.Image_ID.duplicated().any())
    check('segmentation identity and split', split.equals(seg[split.columns]))
    usable = seg[seg.Processing_Status.eq('success')]
    check('912 usable images', len(usable) == 912)
    flow = []
    for name, expected in [('development', (173, 702, 687)), ('holdout', (58, 234, 225))]:
        part = seg[seg.Split.eq(name)]
        success = part[part.Processing_Status.eq('success')]
        counts = (part.Participant_ID.nunique(), len(part), len(success))
        check(name + ' sample counts', counts == expected)
        check(name + ' participants retained', success.Participant_ID.nunique() == expected[0])
        flow.append(dict(split=name, participants=counts[0], collected=counts[1], usable=counts[2],
                         negative=int(success.Label.eq('negative').sum()), cataract=int(success.Label.eq('cataract').sum())))
    pd.DataFrame(flow).to_csv(out / 'worker_sample_flow.csv', index=False)
    dev = usable[usable.Split.eq('development')]
    check('fixed development folds cover usable images', not folds.Image_ID.duplicated().any() and set(folds.Image_ID) == set(dev.Image_ID))
    check('participant grouping within CV', folds.groupby('Participant_ID').fold.nunique().max() == 1)
    check('five folds', set(folds.fold) == set(range(1, 6)))
    cv = read(ROOT / 'data/worker/cv_training.csv')
    cv_out = []
    for strategy in ('head_only', 'last_stage_head'):
        oof = read(ROOT / ('predictions/worker/moderate_' + strategy + '_development_oof.csv'))
        check(strategy + ' OOF coverage', len(oof) == 687 and not oof.Image_ID.duplicated().any() and set(oof.Image_ID) == set(dev.Image_ID))
        joined = folds.merge(oof, on=['Image_ID', 'Participant_ID'], validate='one_to_one')
        check(strategy + ' original folds', len(joined) == len(folds) and joined.fold_x.equals(joined.fold_y))
        check(strategy + ' OOF labels', np.array_equal(oof.set_index('Image_ID').label.sort_index().to_numpy(dtype=int),
            dev.set_index('Image_ID').Label.eq('cataract').sort_index().to_numpy(dtype=int)))
        for fold, pred in oof.groupby('fold'):
            metrics = core.metrics(pred)
            recorded = cv[cv.strategy.eq(strategy) & cv.fold.eq(fold)].iloc[0]
            check(strategy + ' fold ' + str(fold) + ' metrics', all(np.isclose(metrics[k], recorded[k], rtol=0, atol=1e-12)
                                                                   for k in ('auc', 'sensitivity', 'specificity')))
        part = cv[cv.strategy.eq(strategy)]
        row = {'strategy': strategy, 'median_epoch': int(part.best_epoch.median())}
        check(strategy + ' refit epochs', row['median_epoch'] == settings['worker']['refit_epochs'][strategy])
        for metric in ('auc', 'sensitivity', 'specificity'):
            row['mean_' + metric] = float(part[metric].mean())
            row['sd_' + metric] = float(part[metric].std(ddof=1))
        cv_out.append(row)
    pd.DataFrame(cv_out).to_csv(out / 'worker_cv_recomputed.csv', index=False)

    worker_rows, intervals = [], []
    expected_counts = {'SLID_B7_unfinetuned': [64, 128, 12, 21],
                       'moderate_head_only': [45, 147, 2, 31],
                       'moderate_last_stage_head': [169, 23, 3, 30]}
    hold = usable[usable.Split.eq('holdout')].set_index('Image_ID')
    check('worker primary threshold preserved', core.THRESHOLD == settings['worker']['threshold'] and settings['worker']['operator'] == '>')
    for stem, counts in expected_counts.items():
        pred = read(ROOT / ('predictions/worker/' + stem + '_holdout.csv'))
        check(stem + ' sample coverage', len(pred) == 225 and not pred.Image_ID.duplicated().any() and set(pred.Image_ID) == set(hold.index))
        check(stem + ' participant identities', pred.set_index('Image_ID').Participant_ID.sort_index().equals(hold.Participant_ID.sort_index()))
        check(stem + ' labels', np.array_equal(pred.set_index('Image_ID').label.sort_index().to_numpy(dtype=int),
                                              hold.Label.eq('cataract').sort_index().to_numpy(dtype=int)))
        check(stem + ' finite probabilities', pred.prob_cataract.between(0, 1).all())
        m = core.metrics(pred)
        check(stem + ' primary confusion counts', [m[k] for k in ('tn', 'fp', 'fn', 'tp')] == counts)
        worker_rows.append({'model': stem, **m})
        if args.bootstrap:
            print('Participant bootstrap: ' + stem, flush=True)
            ci = core.bootstrap_ci(pred, settings['worker']['bootstrap_reps'], settings['worker']['training_seed'])
            for metric, bounds in ci.items():
                intervals.append(dict(model=stem, metric=metric, ci_low=bounds[0], ci_high=bounds[1]))
    pd.DataFrame(worker_rows).to_csv(out / 'worker_holdout_recomputed.csv', index=False)
    if intervals:
        pd.DataFrame(intervals).to_csv(out / 'worker_bootstrap_recomputed.csv', index=False)

    split_sets = []
    for name, n in [('train', 1381), ('val', 461), ('test', 461)]:
        frame = read(ROOT / ('data/slid/splits/' + name + '.csv'))
        check('SLID ' + name + ' sample', len(frame) == n and not frame.filename.duplicated().any())
        split_sets.append(set(frame.filename))
    check('SLID image separation', all(not split_sets[i] & split_sets[j] for i in range(3) for j in range(i)))
    table = read(ROOT / 'predictions/slid_five_models.csv')
    test = read(ROOT / 'data/slid/splits/test.csv')
    check('SLID predictions order and labels', table[['filename', 'label']].equals(test[['filename', 'label']]))
    y = table.label.to_numpy(dtype=int)
    p = table.EfficientNetB7_prob_positive.to_numpy(dtype=float)
    check('SLID positive and negative counts', y.sum() == 44 and len(y) == 461)
    fpr, tpr, thresholds = roc_curve(y, p)
    threshold = float(thresholds[np.argmax(tpr-fpr)])
    check('SLID exact Youden threshold', threshold == settings['slid']['youden_threshold'])
    threshold_rows = []
    for label, t, op, counts in [('default', .5, '>=', [407, 10, 4, 40]),
                                ('Youden', threshold, '>=', [403, 14, 1, 43])]:
        m = threshold_metrics(y, p, t, op)
        check('SLID ' + label + ' confusion counts', [m[k] for k in ('tn', 'fp', 'fn', 'tp')] == counts)
        threshold_rows.append(dict(setting=label, **m))
    pd.DataFrame(threshold_rows).to_csv(out / 'slid_threshold_recomputed.csv', index=False)
    bins, ece = [], 0.0
    edges = np.linspace(0, 1, 11)
    for i in range(10):
        take = (p >= edges[i]) & ((p < edges[i+1]) if i < 9 else (p <= edges[i+1]))
        if take.any():
            ece += take.mean() * abs(y[take].mean() - p[take].mean())
            bins.append(dict(bin=i, count=int(take.sum()), mean_score=float(p[take].mean()), positive_fraction=float(y[take].mean())))
    pd.DataFrame(bins).to_csv(out / 'slid_calibration_bins.csv', index=False)
    calibration = dict(brier=float(np.mean((p-y)**2)), ece_10_bins=float(ece), auc=float(roc_auc_score(y, p)))
    check('SLID Brier/ECE values', round(calibration['brier'], 4) == .0233 and round(ece, 4) == .0482)
    (out / 'slid_calibration_recomputed.json').write_text(json.dumps(calibration, indent=2), encoding='utf-8')
    model_rows = []
    for name in boot.MODEL_ORDER:
        scores = table[name + '_prob_positive'].to_numpy(dtype=float)
        check(name + ' finite probabilities', np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all())
        m = boot.point_metrics(y, table[name + '_pred'].to_numpy(dtype=int), scores)
        model_rows.append({'Model': name, **m})
    pd.DataFrame(model_rows).to_csv(out / 'slid_later_prediction_estimates.csv', index=False)
    if args.bootstrap:
        print('SLID stratified bootstrap: 10000 resamples, five models', flush=True)
        indices = boot._bootstrap_counts(len(y), y == 1, settings['slid']['bootstrap_reps'],
                                        np.random.default_rng(settings['slid']['bootstrap_seed']))
        rows = []
        for name in boot.MODEL_ORDER:
            vals = boot._bootstrap_metrics(y, table[name + '_pred'].to_numpy(dtype=int),
                                           table[name + '_prob_positive'].to_numpy(dtype=float), *indices)
            for metric in boot.METRICS:
                low, high = np.quantile(vals[metric], [.025, .975], method='linear')
                rows.append(dict(Model=name, Metric=metric, CI_low=float(low), CI_high=float(high)))
        pd.DataFrame(rows).to_csv(out / 'slid_bootstrap_recomputed.csv', index=False)
    report['status'] = 'passed'
    report['checks_passed'] = len(report['checks'])
    report['provenance_note'] = ('SLID CvT/B4 saved predictions differ by one classification each from historical '
                                 'Table 1 point estimates. These outputs describe the saved prediction snapshot; '
                                 'see README.md. Worker results refer to the same-source internal reassessment.')
    (out / 'verification_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'checks_passed': len(report['checks']),
                      'output': str(out), 'bootstrap_recomputed': args.bootstrap}, indent=2), flush=True)


if __name__ == '__main__':
    main()
