"""Apply full-fit unsupervised models to one trajectory CSV without using labels."""

import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(next(p for p in _ProjectPath(__file__).resolve().parents if (p / "pyproject.toml").is_file()) / "src"))

from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from trajectory_cleanup.episode_features import FEATURES, legacy_episode_features as episode_features
from trajectory_cleanup.cell_features import make_context
from prepare_features import CLEAN_FEATURES,isolation_features
HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('input',type=Path);parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
if args.output.exists():raise FileExistsError('Choose a new output folder')
data=pd.read_csv(args.input,low_memory=False)
needed=['step','timestamp','eci_nci','network','latitude','longitude','outer_radius']
if any(x not in data for x in needed):raise ValueError('Missing required column: '+', '.join(x for x in needed if x not in data))
if data.step.isna().any() or data.step.duplicated().any():raise ValueError('step must be unique and nonmissing')
for c in ['indoor','celltype_name']:
 if c not in data:data[c]=pd.NA
raw=data[needed+['indoor','celltype_name']].copy()
rows,ep=episode_features(raw);checked,cx=make_context(raw)
if not np.array_equal(rows.episode_id.to_numpy(),checked.episode_id.to_numpy()):raise ValueError('Episode alignment error')
ids=rows.episode_id.to_numpy(dtype=np.int64)-1
cell=cx.to_numpy(dtype=np.float32);unknown=~np.isfinite(cell)
x=np.column_stack((ep[FEATURES].to_numpy(dtype=np.float32),np.where(unknown,0,cell),unknown.astype(np.float32)))
iso=isolation_features(ep)[CLEAN_FEATURES].to_numpy(dtype=np.float32)
x[~np.isfinite(x)]=np.nan;iso[~np.isfinite(iso)]=np.nan
rare=joblib.load(HERE/'model_run/models/rare_cluster.joblib');forest=joblib.load(HERE/'model_run/models/isolation_forest.joblib')
clusters=rare['estimator'].predict(rare['preprocessor'].transform(x));score=-forest['estimator'].score_samples(forest['imputer'].transform(iso))
flags={'rare_cluster':np.isin(clusters,rare['rare_clusters'])[ids],'isolation_forest':(score>=forest['threshold'])[ids]}
args.output.mkdir(parents=True)
for model,pred in flags.items():
 frame=data.copy()
 if 'suspicious' in frame:
  if 'input_suspicious' in frame:raise ValueError('Input has both suspicious and input_suspicious')
  frame=frame.rename(columns={'suspicious':'input_suspicious'})
 frame['suspicious']=pred;frame['model_suspicious']=pred;frame['prediction_scope']='full_fit_application'
 if model=='rare_cluster':frame['cluster_id']=clusters[ids]
 else:frame['isolation_score']=score[ids]
 frame.to_csv(args.output/f'{model}_labeled.csv',index=False);frame.loc[~pred].to_csv(args.output/f'{model}_retained.csv',index=False);frame.loc[pred].to_csv(args.output/f'{model}_suspicious.csv',index=False)
 print(model, 'records',len(frame),'suspicious',int(pred.sum()))
