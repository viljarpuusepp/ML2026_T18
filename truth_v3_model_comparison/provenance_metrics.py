"""Report agreement by current label origin and trajectory."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from export_results import METHODS, metrics
ROOT=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
manifest=json.loads((ROOT/'prepared/manifest.json').read_text(encoding='utf8'))
z=np.load(ROOT/'prepared/features.npz');y=z['truth'].astype(bool);origins=[];added=[]
for group in manifest['boundaries']:
 frame=pd.read_csv(ROOT/'dataset/sources'/f"{group['trajectory_id']}.csv",usecols=['step','label_source','v3_added_suspicious'],low_memory=False)
 a,b=group['row_start'],group['row_end'];assert np.array_equal(frame.step.to_numpy(),z['row_step'][a:b])
 origins.append(frame.label_source.to_numpy());added.append(frame.v3_added_suspicious.to_numpy(dtype=bool))
origins=np.concatenate(origins);added=np.concatenate(added)
populations={'all':np.ones(len(y),bool),'direct_manual':np.isin(origins,['manual_v2','manual_v3_additional']),'v3_additional_manual':added,'manual_v2_unchanged':origins=='manual_v2','duplicate_resolved':origins=='manual_v2_duplicate_any_suspicious','truth_v1_generated':origins=='truth_v1_rule'}
rows=[];per=[]
for scope,file in [('out_of_fold','oof_predictions.npz'),('full_fit','full_fit_predictions.npz')]:
 data=np.load(ROOT/'model_run'/file)
 for method in METHODS:
  pred=data[method].astype(bool)
  for origin,mask in populations.items():
   rows.append({'scope':scope,'method':method,'label_origin':origin,**metrics(y[mask],pred[mask])})
   for g in manifest['boundaries']:
    a,b=g['row_start'],g['row_end'];m=mask[a:b]
    per.append({'scope':scope,'trajectory_id':g['trajectory_id'],'method':method,'label_origin':origin,**metrics(y[a:b][m],pred[a:b][m])})
pd.DataFrame(rows).to_csv(ROOT/'results/metrics_by_label_origin.csv',index=False)
pd.DataFrame(per).to_csv(ROOT/'results/metrics_by_trajectory_and_origin.csv',index=False)
print('Saved per-origin and per-trajectory held-out and full-fit metrics.')
