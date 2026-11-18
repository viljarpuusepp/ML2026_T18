"""Break down reference-positive recall by v5 label source and v4 pattern."""
from pathlib import Path
import json,numpy as np,pandas as pd
HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name;manifest=json.loads((HERE/'prepared/manifest.json').read_text(encoding='utf8'));z=np.load(HERE/'prepared/features.npz');frames=[]
for b in manifest['boundaries']:
 d=pd.read_csv(HERE/'dataset/sources'/f"{b['trajectory_id']}.csv",usecols=['step','v3_label_available','v3_suspicious','v4_pattern_suspicious','v4_pattern'],low_memory=False);a,c=b['row_start'],b['row_end'];assert np.array_equal(d.step.to_numpy(),z['row_step'][a:c]);frames.append(d)
d=pd.concat(frames,ignore_index=True);available=d.v3_label_available.to_numpy(dtype=bool);v3=d.v3_suspicious.eq(True).to_numpy();v4=d.v4_pattern_suspicious.to_numpy(dtype=bool);pattern=d.v4_pattern.fillna('').to_numpy();assert np.array_equal(v3|v4,z['truth'].astype(bool))
cohorts={'v3_and_v4':v3&v4,'v3_only':v3&~v4,'v4_only_v3_available':~v3&v4&available,'v4_only_v3_unavailable':v4&~available,'pattern_ABA':v4&(pattern=='ABA'),'pattern_ABBA':v4&(pattern=='ABBA'),'pattern_ABnA':v4&(pattern=='ABnA')}
rows=[]
for scope,file in [('out_of_fold','oof_predictions.npz'),('full_fit','full_fit_predictions.npz')]:
 base=np.load(HERE/'model_run'/file);ens=np.load(HERE/'ensemble_run'/file)
 if scope=='out_of_fold':assert np.array_equal(base['fold'],ens['fold'])
 for name in ['rare_cluster','isolation_forest','knn','random_forest','hist_gradient_boosting','either_model','both_models','truth_v1','reachu']:
  pred=(ens['random_forest']|ens['hist_gradient_boosting']) if name=='either_model' else ((ens['random_forest']&ens['hist_gradient_boosting']) if name=='both_models' else (ens[name] if name in ['random_forest','hist_gradient_boosting'] else base[name])).astype(bool)
  for cohort,mask in cohorts.items():
   n=int(mask.sum());matched=int((pred&mask).sum());rows.append(dict(scope=scope,method=name,cohort=cohort,reference_positive=n,model_flagged=matched,model_not_flagged=n-matched,recall=matched/n if n else np.nan))
pd.DataFrame(rows).to_csv(HERE/'results/recall_by_label_source.csv',index=False);print('Wrote label-source and pattern recall breakdown.')
