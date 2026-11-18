"""Export v5 predictions and compare them with v5, v4 and v3 labels."""
from pathlib import Path
import json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
z=np.load(HERE/'prepared/features.npz');manifest=json.loads((HERE/'prepared/manifest.json').read_text(encoding='utf8'));bounds=manifest['boundaries'];models=['rare_cluster','isolation_forest','knn','random_forest','hist_gradient_boosting','either_model','both_models','truth_v1','reachu'];output=HERE/'results'
if output.exists():raise FileExistsError(output)
output.mkdir()
pred={}
for scope,file in [('out_of_fold','oof_predictions.npz'),('full_fit','full_fit_predictions.npz')]:
 base=np.load(HERE/'model_run'/file);ens=np.load(HERE/'ensemble_run'/file)
 if scope=='out_of_fold' and not np.array_equal(base['fold'],ens['fold']):raise ValueError('Incompatible outer-fold assignments')
 d={k:base[k] for k in base.files}
 for k in ['random_forest','hist_gradient_boosting','random_forest_score','hist_gradient_boosting_score']:d[k]=ens[k]
 d['either_model']=d['random_forest']|d['hist_gradient_boosting'];d['both_models']=d['random_forest']&d['hist_gradient_boosting'];pred[scope]=d
ys=z['truth'].astype(bool);manual=z['manual'].astype(bool);v3=z['v3_truth'].astype(bool);v4=[]
for group in bounds:
 frame=pd.read_csv(HERE/'dataset/sources'/f"{group['trajectory_id']}.csv",usecols=['step','v4_pattern_suspicious'],low_memory=False);a,b=group['row_start'],group['row_end'];assert np.array_equal(frame.step.to_numpy(),z['row_step'][a:b]);v4.append(frame.v4_pattern_suspicious.to_numpy(dtype=bool))
v4=np.concatenate(v4)
references={'truth_v5_all':(ys,np.ones(len(ys),bool)),'v4_pattern_all':(v4,np.ones(len(ys),bool)),'v3_direct_manual':(v3,manual)}
def metrics(y,p):
 tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum());div=lambda a,b:a/b if b else np.nan
 return dict(records=len(y),TP=tp,FP=fp,FN=fn,TN=tn,precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),retained=int((~p).sum()),retention=div(tn+fn,len(y)))
rows=[];per=[];coverage=[]
for scope,d in pred.items():
 for method in models:
  flags=d[method].astype(bool)
  for ref,(truth,mask) in references.items():
   rows.append(dict(scope=scope,method=method,reference=ref,**metrics(truth[mask],flags[mask])))
   for group in bounds:
    a,b=group['row_start'],group['row_end'];m=mask[a:b]
    per.append(dict(scope=scope,method=method,reference=ref,trajectory=group['trajectory_id'],**metrics(truth[a:b][m],flags[a:b][m])))
   if scope=='out_of_fold':
    for fold in range(1,6):
     m=mask&(d['fold']==fold);rows.append(dict(scope=scope,method=method,reference=ref,fold=fold,**metrics(truth[m],flags[m])))
pd.DataFrame(rows).to_csv(output/'agreement_metrics.csv',index=False);pd.DataFrame(per).to_csv(output/'metrics_by_trajectory.csv',index=False)
for group in bounds:
 name=group['trajectory_id'];a,b=group['row_start'],group['row_end'];df=pd.read_csv(HERE/'dataset/sources'/f'{name}.csv',low_memory=False)
 if not np.array_equal(df.step.to_numpy(),z['row_step'][a:b]) or not np.array_equal(df.truth_v5_suspicious.to_numpy(dtype=bool),ys[a:b]):raise ValueError('Row or label mismatch')
 bins=pd.to_datetime(df.timestamp,format='mixed',utc=True,errors='coerce');buckets=bins.dt.floor('10s');unreliable=set(buckets[(bins.diff().dt.total_seconds()<=0)|bins.isna()].dropna())
 compare=df[['step','timestamp','latitude','longitude']].copy()
 for scope,d in pred.items():
  short='oof' if scope=='out_of_fold' else 'full'
  for method in ['rare_cluster','isolation_forest','knn','truth_v1','reachu']:compare[f'{short}_{method}_suspicious']=d[method][a:b].astype(bool)
  dest=output/scope/name;dest.mkdir(parents=True,exist_ok=True)
  for method in models:
   flags=d[method][a:b].astype(bool);frame=df.copy();frame['suspicious']=flags;frame['model_suspicious']=flags;frame['prediction_scope']=scope
   if scope=='out_of_fold':frame['evaluation_fold']=d['fold'][a:b]
   if method=='knn':frame['model_score']=d['knn_score'][a:b]
   elif method=='isolation_forest':frame['anomaly_score']=d['isolation_score'][a:b]
   elif method=='rare_cluster':frame['cluster_id']=d['cluster_id'][a:b]
   elif method in ['random_forest','hist_gradient_boosting']:frame['model_score']=d[method+'_score'][a:b]
   elif method in ['either_model','both_models']:
    frame['random_forest_score']=d['random_forest_score'][a:b];frame['hist_gradient_boosting_score']=d['hist_gradient_boosting_score'][a:b]
   masks={'labeled':np.ones(len(flags),bool),'retained':~flags,'suspicious':flags}
   if scope=='out_of_fold':masks.update({'false_positive_v5':flags&~ys[a:b],'false_negative_v5':~flags&ys[a:b]})
   for suffix,mask in masks.items():
    path=dest/f'{method}_{suffix}.csv';frame.loc[mask].to_csv(path,index=False);written=pd.read_csv(path,usecols=['step']);assert np.array_equal(written.step.to_numpy(),df.step.to_numpy()[mask]),(scope,name,method,suffix)
   retained=set(buckets[~flags].dropna());lost=set(buckets.dropna())-retained
   coverage.append(dict(scope=scope,trajectory=name,method=method,observed_10s_intervals=buckets.nunique(),intervals_with_retained=len(retained),intervals_without_retained=len(lost),intervals_with_nonpositive_gap=len(unreliable),lost_intervals_with_nonpositive_gap=len(lost&unreliable),invalid_timestamps=int(bins.isna().sum())))
 cdir=output/'comparison';cdir.mkdir(exist_ok=True);compare.to_csv(cdir/f'{name}_comparison.csv',index=False)
 print('Exported',name,flush=True)
pd.DataFrame(coverage).to_csv(output/'coverage_10_seconds.csv',index=False)
print('Verified row partitions for all methods, scopes and trajectories.',flush=True)
