"""Verify label provenance, record alignment, group folds and metrics."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name;ROOT=Path(r'C:\Run\ut\Machine Learning\ReachU');z=np.load(HERE/'prepared/features.npz');m=json.loads((HERE/'prepared/manifest.json').read_text(encoding='utf8'));base=np.load(HERE/'model_run/oof_predictions.npz');ens=np.load(HERE/'ensemble_run/oof_predictions.npz');metadata=json.loads((HERE/'model_run/model_metadata.json').read_text(encoding='utf8'));emeta=json.loads((HERE/'ensemble_run/metadata.json').read_text(encoding='utf8'))
assert len(z['truth'])==535572 and len(m['boundaries'])==23 and m['first_dataset_excluded'] and len(m['episode_features'])==35
assert not any('suspicious' in x or 'label' in x or x=='pattern' for x in m['episode_features'])
assert np.array_equal(base['fold'],ens['fold']) and np.isin(base['fold'],[1,2,3,4,5]).all()
for meta in [metadata,emeta]:
 for fold in meta['folds']:
  assert not set(fold['training_groups'])&set(fold['test_groups'])
  assert set(z['row_group'][base['fold']==fold['fold']])==set(fold['test_groups'])
for fold in emeta['folds']:
 mask=ens['fold']==fold['fold']
 for name,t in fold['thresholds'].items():assert np.array_equal(ens[name][mask],ens[name+'_score'][mask]>=t)
audit=pd.read_csv(HERE/'dataset/input_audit.csv')
for group in m['boundaries']:
 name=group['trajectory_id'];a,b=group['row_start'],group['row_end'];p=HERE/'dataset/sources'/f'{name}.csv';d=pd.read_csv(p,usecols=['step','truth_v5_suspicious','v3_direct_manual'],low_memory=False)
 assert d.step.is_unique and np.array_equal(d.step.to_numpy(),z['row_step'][a:b]) and np.array_equal(d.truth_v5_suspicious.to_numpy(dtype=bool),z['truth'][a:b]) and np.array_equal(d.v3_direct_manual.to_numpy(dtype=bool),z['manual'][a:b])
 row=audit.loc[audit.trajectory.eq(name)].iloc[0]
 for path,expected in [(ROOT/'Labeled v5'/name/(name+'_labeled.csv'),row.v5_sha256),(ROOT/'teammate_v4_unsupervised/dataset/sources'/f'{name}.csv',row.v4_feature_source_sha256)]:
  with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected, f'Input changed: {path}'
with (ROOT/'teammate_v4_unsupervised/prepared/features.npz').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==m['v4_feature_arrays_sha256']
metrics=pd.read_csv(HERE/'results/agreement_metrics.csv');truths={'truth_v5_all':(z['truth'].astype(bool),np.ones(len(z['truth']),bool)),'v3_direct_manual':(z['v3_truth'].astype(bool),z['manual'].astype(bool))}
methods=['rare_cluster','isolation_forest','knn','random_forest','hist_gradient_boosting','either_model','both_models','truth_v1','reachu']
for name in methods:
 p=(ens['random_forest']|ens['hist_gradient_boosting']) if name=='either_model' else ((ens['random_forest']&ens['hist_gradient_boosting']) if name=='both_models' else (ens[name] if name in ('random_forest','hist_gradient_boosting') else base[name])).astype(bool)
 for ref,(y,mask) in truths.items():
  r=metrics.loc[(metrics.scope=='out_of_fold')&(metrics.method==name)&(metrics.reference==ref)&metrics['fold'].isna()].iloc[0]
  assert (int((y&mask&p).sum()),int((~y&mask&p).sum()),int((y&mask&~p).sum()),int((~y&mask&~p).sum()))==(r.TP,r.FP,r.FN,r.TN)
print('PASS: feature exclusion, 23 disjoint trajectory folds, per-fold thresholds, source hashes, label alignment, and v5/v3 confusion matrices.')
