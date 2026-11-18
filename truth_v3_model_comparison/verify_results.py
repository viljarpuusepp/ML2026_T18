"""Verify trajectory folds, label provenance and saved comparison summaries."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
z=np.load(ROOT/'prepared/features.npz');pred=np.load(ROOT/'model_run/oof_predictions.npz')
manifest=json.loads((ROOT/'prepared/manifest.json').read_text(encoding='utf8'))
metadata=json.loads((ROOT/'model_run/model_metadata.json').read_text(encoding='utf8'))
summary=json.loads((ROOT/'dataset/dataset_summary.json').read_text(encoding='utf8'))
assert len(z['truth'])==summary['rows'] and len(manifest['groups'])==summary['trajectories']
assert np.isin(pred['fold'],[1,2,3,4,5]).all()
for fold in metadata['folds']:
 assert not set(fold['training_groups']) & set(fold['test_groups'])
 assert set(z['row_group'][pred['fold']==fold['fold']])==set(fold['test_groups'])
for group in manifest['boundaries']:
 a,b=group['row_start'],group['row_end'];df=pd.read_csv(ROOT/'dataset/sources'/f"{group['trajectory_id']}.csv",usecols=['step','truth_v3_suspicious','label_origin','v3_added_suspicious'],low_memory=False)
 assert df.step.is_unique and np.array_equal(df.step.to_numpy(),z['row_step'][a:b])
 assert np.array_equal(df.truth_v3_suspicious.to_numpy(dtype=bool),z['truth'][a:b])
 assert np.array_equal(df.label_origin.eq('manually_labeled').to_numpy(),z['manual'][a:b])
 assert df.loc[df.v3_added_suspicious,'label_origin'].eq('manually_labeled').all()
metrics=pd.read_csv(ROOT/'results/metrics_by_label_origin.csv')
y=z['truth'].astype(bool);manual=z['manual'].astype(bool)
for name in ['rare_cluster','isolation_forest','knn','truth_v1','reachu']:
 p=pred[name].astype(bool);m=manual;r=metrics.query("scope=='out_of_fold' and label_origin=='direct_manual' and method==@name").iloc[0]
 assert (int((y&m&p).sum()),int((~y&m&p).sum()),int((y&m&~p).sum()),int((~y&m&~p).sum()))==(r.TP,r.FP,r.FN,r.TN)
audit=pd.read_csv(ROOT/'dataset/input_audit.csv')
base=Path(r'C:\Run\ut\Machine Learning\ReachU')
for row in audit.itertuples():
 old=base/'truth_v2_model_comparison_v3_with_first/dataset/sources'/f'{row.trajectory_id}.csv'
 lab=base/'Labeled v3/First dataset/ground_truth_v3_labeled.csv' if row.trajectory_id=='Data_track1' else base/'Labeled v3'/row.trajectory_id/f'{row.trajectory_id}_labeled.csv'
 for source,expected in [(old,row.old_source_sha256),(lab,row.v3_label_sha256)]:
  with source.open('rb') as f:
   assert hashlib.file_digest(f,'sha256').hexdigest()==expected, f'Input changed: {source}'
print('PASS: trajectory-isolated folds, row alignment, manual v3 origins, direct-manual confusion matrices, and input hashes.')
