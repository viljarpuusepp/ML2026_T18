"""Summarize trajectory-held-out comparisons against distinct references."""
from pathlib import Path
import json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
z=np.load(HERE/'prepared/features.npz');d=pd.read_csv(HERE/'results/agreement_metrics.csv');c=pd.read_csv(HERE/'results/coverage_10_seconds.csv');km=json.loads((HERE/'model_run/model_metadata.json').read_text(encoding='utf8'));em=json.loads((HERE/'ensemble_run/metadata.json').read_text(encoding='utf8'))
methods=['rare_cluster','isolation_forest','knn','random_forest','hist_gradient_boosting','either_model','both_models','truth_v1','reachu']
def pct(x):return f'{x:.2%}' if pd.notna(x) else 'undefined'
def table(ref):
 rows=['| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for name in methods:
  r=d.loc[(d.scope=='out_of_fold')&(d.reference==ref)&(d.method==name)&d['fold'].isna()].iloc[0];rows.append(f'| {name} | {int(r.TP):,} | {int(r.FP):,} | {int(r.FN):,} | {int(r.TN):,} | {pct(r.precision)} | {pct(r.recall)} | {pct(r.f1)} | {pct(r.retention)} |')
 return rows
lines=['# Truth v5 model comparison','',f"The 23 newer trajectories contain {len(z['truth']):,} records, including {int(z['truth'].sum()):,} v5-suspicious records. The first dataset is excluded; no application filter is applied. V5 is the union of v3 decisions and v4 pattern-based removals.",'','## Five-fold trajectory-held-out agreement against v5','','Positive means suspicious/remove. Labels are reference decisions, including rule- and pattern-derived labels; these are not verified physical positions.','']+table('truth_v5_all')
lines+=['','## Agreement against the original v3 direct-manual decisions','',f"This is a different reference on {int(z['manual'].sum()):,} matched records; it uses the original v3 decision rather than v5's union label. The subset does not cover v4-only records and is not independently verified physical ground truth.",'']+table('v3_direct_manual')
lines+=['','## Training and threshold selection','','All five folds hold out entire trajectories. KNN and the two tree ensembles use two additional training-only grouped folds to choose thresholds by F1 against v5. Both unsupervised models and both rules use no labels for fitting. Either/both are fixed combinations of the tree decisions.','', '| Fold | KNN | Random forest | Histogram boosting |','|---|---:|---:|---:|']
for a,b in zip(km['folds'],em['folds']):
 assert a['fold']==b['fold'];lines.append(f"| {a['fold']} | {a['knn_threshold']:.3f} | {b['thresholds']['random_forest']:.3f} | {b['thresholds']['hist_gradient_boosting']:.3f} |")
lines+=['','## Observed 10-second coverage','','Intervals are counted per trajectory from the original timestamps; empty input intervals are excluded. A retained record is not necessarily physically correct, and timestamps may be wrong.']
for method in methods:
 q=c.loc[(c.scope=='out_of_fold')&(c.method==method)];lines.append(f"- {method}: {int(q.observed_10s_intervals.sum()):,} observed intervals; {int(q.intervals_without_retained.sum()):,} have no retained record.")
counts=np.bincount(z['row_episode']);pos=np.bincount(z['row_episode'],weights=z['truth'].astype(int));mixed=(pos>0)&(pos<counts);minimum=int(np.minimum(pos[mixed],counts[mixed]-pos[mixed]).sum())
lines+=['',f"There are {int(mixed.sum()):,} episodes with both positive and negative v5 records. Any method constrained to one decision per episode must disagree with at least {minimum:,} v5 record labels. The rule baselines need not share this constraint."]
lines+=['','## Interpretation and limits','','The v5 labels include v4 pattern-based removals, so v5 agreement measures how closely a method reproduces that combined decision; it does not establish accuracy against actual movement. Pattern labels and contextual model features may share structure. The per-trajectory and separate v3-manual tables are important because labels and errors are unevenly distributed.','', 'Model choices and features were informed by earlier experiments on these trajectories. Although each out-of-fold prediction holds out its trajectory, this is not an untouched external evaluation of the entire model-selection process. Full-fit results on these same records are in-sample. Features use later observations and are intended for offline processing.']
(HERE/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print((HERE/'SUMMARY.md').read_text(encoding='utf8'),flush=True)
