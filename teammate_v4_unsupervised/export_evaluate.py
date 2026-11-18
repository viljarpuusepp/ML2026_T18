"""Export unsupervised decisions and calculate conditional label agreement."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
manifest=json.loads((HERE/'prepared/manifest.json').read_text(encoding='utf8'))
z=np.load(HERE/'prepared/features.npz');models=['rare_cluster','isolation_forest']
preds={'out_of_fold':np.load(HERE/'model_run/oof_predictions.npz'),'full_fit':np.load(HERE/'model_run/full_fit_predictions.npz')}
out=HERE/'results'
if out.exists():raise FileExistsError(out)
out.mkdir()
def metrics(ref,pred):
 tp=int((ref&pred).sum());fp=int((~ref&pred).sum());fn=int((ref&~pred).sum());tn=int((~ref&~pred).sum())
 div=lambda x,y:float(x/y) if y else np.nan
 return dict(records=len(ref),TP=tp,FP=fp,FN=fn,TN=tn,precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),retained=int((~pred).sum()),retention=div(tn+fn,len(ref)))
refs={'pattern_label_1':(z['pattern_label'].astype(bool),np.ones(len(z['row_step']),bool)), 'transition_label_1':(z['transition_label'].astype(bool),np.ones(len(z['row_step']),bool)),'v3_all_available':(z['v3_truth'].astype(bool),z['v3_available'].astype(bool)),'v3_direct_manual':(z['v3_truth'].astype(bool),z['v3_available'].astype(bool)&z['v3_manual'].astype(bool))}
summary=[];per=[];coverage=[]
for scope,predictions in preds.items():
 for model in models:
  pred=predictions[model].astype(bool)
  for ref,(y,mask) in refs.items():
   summary.append(dict(scope=scope,method=model,reference=ref,**metrics(y[mask],pred[mask])))
   for group in manifest['boundaries']:
    a,b=group['row_start'],group['row_end'];m=mask[a:b]
    per.append(dict(scope=scope,method=model,reference=ref,trajectory=group['trajectory_id'],**metrics(y[a:b][m],pred[a:b][m])))
pd.DataFrame(summary).to_csv(out/'agreement_metrics.csv',index=False);pd.DataFrame(per).to_csv(out/'metrics_by_trajectory.csv',index=False)
for group in manifest['boundaries']:
 name=group['trajectory_id'];a,b=group['row_start'],group['row_end'];df=pd.read_csv(HERE/'dataset/sources'/f'{name}.csv',low_memory=False)
 if len(df)!=b-a or not np.array_equal(df.step.to_numpy(),z['row_step'][a:b]):raise AssertionError('Record order mismatch')
 bins=pd.to_datetime(df.timestamp,utc=True,format='mixed',errors='coerce').dt.floor('10s')
 for scope,decisions in preds.items():
  dest=out/scope/name;dest.mkdir(parents=True,exist_ok=True)
  for model in models:
   flags=decisions[model][a:b].astype(bool);labeled=df.copy();labeled['suspicious']=flags;labeled['model_suspicious']=flags;labeled['prediction_scope']=scope
   if scope=='out_of_fold':labeled['evaluation_fold']=decisions['fold'][a:b]
   if model=='rare_cluster':labeled['cluster_id']=decisions['cluster_id'][a:b]
   else:labeled['isolation_score']=decisions['isolation_score'][a:b]
   labeled.to_csv(dest/f'{model}_labeled.csv',index=False)
   labeled.loc[~flags].to_csv(dest/f'{model}_retained.csv',index=False)
   labeled.loc[flags].to_csv(dest/f'{model}_suspicious.csv',index=False)
   for suffix,expected in [('labeled',df.step.to_numpy()),('retained',df.step.to_numpy()[~flags]),('suspicious',df.step.to_numpy()[flags])]:
    check=pd.read_csv(dest/f'{model}_{suffix}.csv',usecols=['step'],low_memory=False)
    if not np.array_equal(check.step.to_numpy(),expected):raise AssertionError((scope,name,model,suffix))
   total=bins.nunique();kept=bins.loc[~flags].nunique()
   coverage.append(dict(trajectory=name,scope=scope,method=model,observed_10s_intervals=total,intervals_with_retained_record=kept,intervals_without_retained_record=total-kept,invalid_timestamps=int(bins.isna().sum()),retained=int((~flags).sum())))
 print('Exported',name,flush=True)
pd.DataFrame(coverage).to_csv(out/'coverage_10_seconds.csv',index=False)
print('All outputs verified against predictions.',flush=True)
