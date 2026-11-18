"""Summarize held-out decisions and conditional agreement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
z=np.load(HERE/'prepared/features.npz');data=pd.read_csv(HERE/'results/agreement_metrics.csv');coverage=pd.read_csv(HERE/'results/coverage_10_seconds.csv');audit=pd.read_csv(HERE/'dataset/input_audit.csv')
def get(method,ref):return data.loc[(data.scope=='out_of_fold')&(data.method==method)&(data.reference==ref)].iloc[0]
def pct(x):return f'{x:.2%}' if pd.notna(x) else 'undefined'
lines=['# Unsupervised results for teammate label sets','',f"Both label sets contain the same {len(z['row_step']):,} records from {len(audit)} trajectories; they were not used to fit or choose either model. The input includes all applications, including {int((~z['v3_available']).sum()):,} records absent from filtered v3, and does not include the first dataset.",'','## Held-out model decisions','', '| Method | Flagged | Retained | Retained % |','|---|---:|---:|---:|']
for m in ['rare_cluster','isolation_forest']:
 q=get(m,'pattern_label_1');lines.append(f'| {m} | {int(q.TP+q.FP):,} | {int(q.retained):,} | {pct(q.retention)} |')
lines+=['','## Agreement with teammate labels','', 'For this table only, `label = 1` is treated as the positive class. Its meaning is not confirmed; pattern labels may describe a pattern rather than an incorrect location. These are agreements with the two separate reference flags, not verified accuracy.','', '| Model | Reference | Both 1 | Model 1 / reference 0 | Model 0 / reference 1 | Precision if 1 is positive | Recall if 1 is positive | F1 |','|---|---|---:|---:|---:|---:|---:|---:|']
for m in ['rare_cluster','isolation_forest']:
 for ref in ['pattern_label_1','transition_label_1']:
  q=get(m,ref);lines.append(f'| {m} | {ref} | {int(q.TP):,} | {int(q.FP):,} | {int(q.FN):,} | {pct(q.precision)} | {pct(q.recall)} | {pct(q.f1)} |')
lines+=['','## Agreement with v3 direct-manual records','',f"Only {int((z['v3_available']&z['v3_manual']).sum()):,} matching direct-manual v3 records are included here. Other v3 labels include inferred or rule-generated decisions. These labels are not independently verified physical positions.",'', '| Model | TP | FP | FN | TN | Precision | Recall | F1 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for m in ['rare_cluster','isolation_forest']:
 q=get(m,'v3_direct_manual');lines.append(f'| {m} | {int(q.TP):,} | {int(q.FP):,} | {int(q.FN):,} | {int(q.TN):,} | {pct(q.precision)} | {pct(q.recall)} | {pct(q.f1)} |')
lines+=['','## Coverage and caveats','', 'Observed 10-second intervals are counted separately by trajectory from original timestamps. Empty input intervals are excluded. Timestamp errors and lack of verified location mean the result does not guarantee a correct point.']
for m in ['rare_cluster','isolation_forest']:
 c=coverage[(coverage.scope=='out_of_fold')&(coverage.method==m)];lines.append(f"- {m}: {int(c.observed_10s_intervals.sum()):,} observed intervals; {int(c.intervals_without_retained_record.sum()):,} have no retained records.")
lines+=['','Rare-cluster rarity is defined by training **episode** share, and Isolation Forest threshold is a training-episode score quantile. The resulting removed record share can be much larger than 5%, particularly when episodes have many records or held-out trajectories differ. Both use offline features from surrounding episodes. Folds isolate trajectories and preprocessors are fitted only on training trajectories. Full-fit outputs on these same records are in-sample.','', 'Unlike the previous filtered-v3 experiment, this run includes all applications and omits the first dataset; the different input population and trajectory folds prevent a direct attribution of changes in metrics to the new labels. The model choices were informed by prior experiments and are not a completely untouched external test.']
(HERE/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf8');print((HERE/'SUMMARY.md').read_text(encoding='utf8'))
