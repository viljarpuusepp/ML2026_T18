"""Summarize held-out agreement with the updated labels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from export_results import METHODS,metrics
ROOT=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
OLDER=Path(r'C:\Run\ut\Machine Learning\ReachU\cell_context_unknown_comparison\model_run\oof_predictions.npz')
summary=json.loads((ROOT/'dataset/dataset_summary.json').read_text(encoding='utf8'))
z=np.load(ROOT/'prepared/features.npz');current=np.load(ROOT/'model_run/oof_predictions.npz');previous=np.load(OLDER)
assert np.array_equal(current['fold'],previous['fold'])
y=z['truth'].astype(bool);manual=z['manual'].astype(bool)
records=[]
for name in METHODS:
 for revision,model in [('previous_labels',previous),('truth_v3',current)]:
  pred=model[name].astype(bool)
  for population,mask in [('direct_manual',manual),('all_labels',np.ones(len(y),dtype=bool))]:
   records.append({'method':name,'trained_on':revision,'evaluation_reference':'truth_v3','population':population,**metrics(y[mask],pred[mask])})
pd.DataFrame(records).to_csv(ROOT/'results/previous_vs_v3_labels.csv',index=False)
report=pd.read_csv(ROOT/'results/metrics_by_label_origin.csv')
main=report.query("scope=='out_of_fold' and label_origin=='direct_manual'")
new=report.query("scope=='out_of_fold' and label_origin=='v3_additional_manual'")
lines=['# Truth v3 model comparison','',f"The same {summary['trajectories']} trajectories contribute {summary['rows']:,} filtered records. The reference contains {summary['truth_v3_suspicious']:,} suspicious records, including {summary['new_v3_manual']:,} newly marked v3 records. The existing case-sensitive first-dataset application allowlist excludes {summary['first_added_excluded_by_existing_allowlist']} other newly marked first-dataset records.",'','The five-fold results below hold out whole trajectories. Positive means suspicious. The direct-manual population contains v2 manual labels and new v3 marks; labels remain inspection decisions, not verified physical accuracy. Training also includes inferred and rule-generated labels.','', '| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
def pc(x):return f'{x:.2%}' if pd.notna(x) else 'undefined'
for _,r in main.iterrows():lines.append(f"| {r.method} | {int(r.TP):,} | {int(r.FP):,} | {int(r.FN):,} | {int(r.TN):,} | {pc(r.precision)} | {pc(r.recall)} | {pc(r.f1)} | {pc(r.retention)} |")
lines+=['','## Newly added manual suspicious records','','This set contains only positive labels. Recall is the percentage flagged among the 1,505 added records; precision cannot be assessed from this positive-only set.','', '| Method | Flagged | Missed | Recall |','|---|---:|---:|---:|']
for _,r in new.iterrows():lines.append(f'| {r.method} | {int(r.TP):,} | {int(r.FN):,} | {pc(r.recall)} |')
lines+=['','## Interpretation','', 'KNN is supervised and is retrained on the updated labels. Rare cluster and Isolation Forest are fitted without labels; if input features and folds are unchanged, label edits do not themselves alter their predictions. Truth v1 and ReachU are unchanged rules.', '', 'The rule-generated portion of the reference is not independent evidence for evaluating Truth v1. The comparison evaluates agreement with manual and inherited labels; timestamps and tower positions are uncertain. Manual suspicious labels are concentrated in a few trajectories. Full-fit results on these trajectories are in-sample; use out-of-fold results for held-out comparisons. The fixed cluster cutoffs and KNN threshold selection were not tuned on outer test labels.', '', 'See `results/metrics_by_trajectory_and_origin.csv` for variation across trajectories and label origins, `results/previous_vs_v3_labels.csv` for previous and new predictions scored on the same updated labels, `results/coverage_10_seconds.csv` for original-timestamp coverage, `FEATURES.md` for inputs, and `README.md` for reproduction and output descriptions.']
lines+=['', 'Model configuration and feature choices were informed by previous experiments on these trajectories. Although each out-of-fold prediction was fitted without that trajectory, this is not a fully untouched external test of the entire model-selection process.']
(ROOT/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print((ROOT/'SUMMARY.md').read_text(encoding='utf8'),flush=True)
