"""Check group separation, row alignment, metrics, coverage and input hashes."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name;INPUT=Path(r'C:\Run\ut\Machine Learning\ReachU\Labeled v4');V3=Path(r'C:\Run\ut\Machine Learning\ReachU\Labeled v3')
z=np.load(HERE/'prepared/features.npz');oof=np.load(HERE/'model_run/oof_predictions.npz');full=np.load(HERE/'model_run/full_fit_predictions.npz')
meta=json.loads((HERE/'model_run/metadata.json').read_text(encoding='utf8'));manifest=json.loads((HERE/'prepared/manifest.json').read_text(encoding='utf8'))
assert len(z['row_step'])==535572 and len(manifest['boundaries'])==23 and np.isin(oof['fold'],[1,2,3,4,5]).all()
assert len(manifest['episode_features'])==35 and len(manifest['isolation_features'])==8 and manifest['labels_used_as_features'] is False
for fold in meta['folds']:
 assert not set(fold['train_groups'])&set(fold['test_groups'])
 assert set(z['row_group'][oof['fold']==fold['fold']])==set(fold['test_groups'])
audit=pd.read_csv(HERE/'dataset/input_audit.csv');coverage=pd.read_csv(HERE/'results/coverage_10_seconds.csv');counts=0
for g in manifest['boundaries']:
 name=g['trajectory_id'];a,b=g['row_start'],g['row_end'];df=pd.read_csv(HERE/'dataset/sources'/f'{name}.csv',usecols=['step','timestamp','pattern_label','transition_label','v3_reference_available','v3_direct_manual'],low_memory=False)
 assert np.array_equal(df.step.to_numpy(),z['row_step'][a:b]);assert np.array_equal(df.pattern_label.to_numpy(),z['pattern_label'][a:b]);assert np.array_equal(df.transition_label.to_numpy(),z['transition_label'][a:b])
 assert np.array_equal(df.v3_reference_available.to_numpy(dtype=bool),z['v3_available'][a:b]);assert np.array_equal(df.v3_direct_manual.to_numpy(dtype=bool),z['v3_manual'][a:b])
 bins=pd.to_datetime(df.timestamp,utc=True,format='mixed',errors='coerce').dt.floor('10s')
 for scope,decisions in [('out_of_fold',oof),('full_fit',full)]:
  for method in ['rare_cluster','isolation_forest']:
   flags=decisions[method][a:b].astype(bool);v=coverage.loc[(coverage.scope==scope)&(coverage.method==method)&(coverage.trajectory==name)].iloc[0]
   assert int(v.observed_10s_intervals)==bins.nunique() and int(v.intervals_with_retained_record)==bins.loc[~flags].nunique();counts+=1
 rec=audit[audit.trajectory.eq(name)].iloc[0]
 for path,expected in [(INPUT/'labels_pattern'/f'{name}.csv',rec.pattern_sha256),(INPUT/'labels_transitions'/f'{name}.csv',rec.transitions_sha256),(V3/name/f'{name}_labeled.csv',rec.v3_sha256)]:
  with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected,f'Changed input: {path}'
metrics=pd.read_csv(HERE/'results/agreement_metrics.csv')
for model in ['rare_cluster','isolation_forest']:
 for reference,y,mask in [('pattern_label_1',z['pattern_label'].astype(bool),np.ones(len(z['row_step']),bool)),('transition_label_1',z['transition_label'].astype(bool),np.ones(len(z['row_step']),bool)),('v3_direct_manual',z['v3_truth'].astype(bool),z['v3_manual'].astype(bool))]:
  pred=oof[model].astype(bool);r=metrics.loc[(metrics.scope=='out_of_fold')&(metrics.method==model)&(metrics.reference==reference)].iloc[0]
  assert (int((y&mask&pred).sum()),int((~y&mask&pred).sum()),int((y&mask&~pred).sum()),int((~y&mask&~pred).sum()))==(r.TP,r.FP,r.FN,r.TN)
print(f'PASS: 23 trajectory-disjoint folds, input hashes, record/label alignment, confusion counts, and {counts} coverage entries.')
