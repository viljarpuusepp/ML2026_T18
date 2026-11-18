"""Prepare label-independent episode features for the 23 teammate trajectories."""

import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(next(p for p in _ProjectPath(__file__).resolve().parents if (p / "pyproject.toml").is_file()) / "src"))

from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from trajectory_cleanup.episode_features import FEATURES, legacy_episode_features as episode_features
from trajectory_cleanup.cell_features import FEATURES as CELL_FEATURES, make_context
from prepare_features import CLEAN_FEATURES,isolation_features
ROOT=Path(r'C:\Run\ut\Machine Learning\ReachU')
HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
INPUT=ROOT/'Labeled v4'
V3=ROOT/'Labeled v3'
RAW=['step','timestamp','rat_id','eci_nci','network','latitude','longitude','indoor','geometry_type','start_angle','end_angle','outer_radius','inner_radius','cell_updated_flag','device','tac','device_interface_type','server','application_name','message_name','celltype_name','apn_name']
def hashfile(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def boolvalues(s):
 z=s.astype('string').str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False})
 if z.isna().any():raise ValueError('Invalid v3 labels')
 return z.to_numpy(dtype=bool)
def labelvalues(s):
 z=pd.to_numeric(s,errors='coerce')
 if not z.isin([0,1]).all():raise ValueError('Teammate labels must be 0 or 1')
 return z.astype(np.int8)
if (HERE/'prepared').exists() or (HERE/'dataset').exists():raise FileExistsError('Use a clean experiment directory')
(HERE/'prepared').mkdir();(HERE/'dataset'/'sources').mkdir(parents=True)
pfiles=sorted((INPUT/'labels_pattern').glob('*.csv'));tfiles=sorted((INPUT/'labels_transitions').glob('*.csv'))
if not pfiles or [p.name for p in pfiles]!=[p.name for p in tfiles]:raise ValueError('Pattern and transition file lists differ')
xs=[];isox=[];row_episode=[];row_group=[];episode_group=[];row_step=[];plabel=[];tlabel=[];truth=[];has_v3=[];v3manual=[];boundaries=[];audit=[];eo=0;ro=0
for gi,pf in enumerate(pfiles):
 tf=INPUT/'labels_transitions'/pf.name;vf=V3/pf.stem/(pf.stem+'_labeled.csv')
 pattern=pd.read_csv(pf,low_memory=False);transition=pd.read_csv(tf,low_memory=False)
 if any(c not in pattern.columns or c not in transition.columns for c in RAW):raise ValueError(f'{pf.name}: missing source field')
 if pattern.step.isna().any() or pattern.step.duplicated().any() or transition.step.isna().any() or transition.step.duplicated().any():raise ValueError(f'{pf.name}: invalid or duplicate steps')
 if len(pattern)!=len(transition) or set(pattern.step)!=set(transition.step):raise ValueError(f'{pf.name}: label-set records differ')
 transition=transition.set_index('step').loc[pattern.step].reset_index()
 try:pd.testing.assert_frame_equal(pattern[RAW].reset_index(drop=True),transition[RAW].reset_index(drop=True),check_dtype=False,check_exact=False,atol=1e-7,rtol=0)
 except AssertionError as e:raise ValueError(f'{pf.name}: raw fields differ between label sets') from e
 p=labelvalues(pattern.label);t=labelvalues(transition.label)
 raw=pattern[RAW].copy()
 assert not any(name in raw.columns for name in ['label','pattern','suspicious'])
 ep_raw,ep=episode_features(raw);cx_raw,cx=make_context(raw)
 if not np.array_equal(ep_raw.episode_id.to_numpy(),cx_raw.episode_id.to_numpy()):raise ValueError('Episode mismatch')
 cell=cx.to_numpy(dtype=np.float32);unknown=~np.isfinite(cell)
 x=np.column_stack((ep[FEATURES].to_numpy(dtype=np.float32),np.where(unknown,0,cell),unknown.astype(np.float32)))
 ix=isolation_features(ep).to_numpy(dtype=np.float32)
 x[~np.isfinite(x)]=np.nan;ix[~np.isfinite(ix)]=np.nan
 ids=ep_raw.episode_id.to_numpy(dtype=np.int64)-1
 if len(ep)!=int(ids.max())+1:raise ValueError('Invalid episode IDs')
 v=pd.read_csv(vf,low_memory=False)
 if v.step.isna().any() or v.step.duplicated().any():raise ValueError(f'{vf.name}: invalid v3 steps')
 check=raw[['step','timestamp','latitude','longitude']].merge(v[['step','timestamp','latitude','longitude','suspicious','label_source','v3_added_suspicious']],on='step',how='left',validate='one_to_one',suffixes=('_input','_v3'),indicator=True)
 have=check._merge.eq('both').to_numpy();matched=check.loc[have]
 tt=pd.to_datetime(matched.timestamp_input,utc=True,format='mixed',errors='coerce');tv=pd.to_datetime(matched.timestamp_v3,utc=True,format='mixed',errors='coerce')
 if not (tt.eq(tv)|(tt.isna()&tv.isna())).all() or not np.isclose(matched.latitude_input,matched.latitude_v3,rtol=0,atol=1e-7,equal_nan=True).all() or not np.isclose(matched.longitude_input,matched.longitude_v3,rtol=0,atol=1e-7,equal_nan=True).all():raise ValueError(f'{pf.name}: v3 identity mismatch')
 y=np.zeros(len(raw),dtype=bool);manual=np.zeros(len(raw),dtype=bool);y[have]=boolvalues(matched.suspicious);manual[have]=(matched.label_source.eq('manual_v2')|boolvalues(matched.v3_added_suspicious)).to_numpy()
 dest=raw.copy();dest['pattern_label']=p;dest['pattern']=pattern.pattern.fillna('').to_numpy()
 for col in [c for c in transition.columns if c.endswith('_transition')]:dest[col]=transition[col].to_numpy()
 dest['transition_label']=t;dest['v3_reference_available']=have;dest['v3_reference_suspicious']=pd.array(np.where(have,y,None),dtype='boolean');dest['v3_direct_manual']=manual
 dest.to_csv(HERE/'dataset/sources'/pf.name,index=False)
 xs.append(x);isox.append(ix);row_episode.append(ids.astype(np.int32)+eo);row_group.append(np.full(len(raw),gi,np.int16));episode_group.append(np.full(len(ep),gi,np.int16));row_step.append(raw.step.to_numpy(dtype=np.int64));plabel.append(p.to_numpy());tlabel.append(t.to_numpy());truth.append(y);has_v3.append(have);v3manual.append(manual)
 boundaries.append({'trajectory_id':pf.stem,'row_start':ro,'row_end':ro+len(raw),'episode_start':eo,'episode_end':eo+len(ep)})
 audit.append({'trajectory':pf.stem,'rows':len(raw),'episodes':len(ep),'pattern_1':int(p.sum()),'transition_1':int(t.sum()),'v3_matched':int(have.sum()),'direct_manual_v3':int(manual.sum()),'pattern_sha256':hashfile(pf),'transitions_sha256':hashfile(tf),'v3_sha256':hashfile(vf)})
 eo+=len(ep);ro+=len(raw);print(f'{gi+1}/{len(pfiles)} {pf.stem}: {len(raw)} rows, {len(ep)} episodes',flush=True)
np.savez(HERE/'prepared/features.npz',episode_x=np.concatenate(xs),isolation_x=np.concatenate(isox),row_episode=np.concatenate(row_episode),row_group=np.concatenate(row_group),episode_group=np.concatenate(episode_group),row_step=np.concatenate(row_step),pattern_label=np.concatenate(plabel),transition_label=np.concatenate(tlabel),v3_truth=np.concatenate(truth),v3_available=np.concatenate(has_v3),v3_manual=np.concatenate(v3manual))
manifest={'boundaries':boundaries,'episode_features':FEATURES+CELL_FEATURES+[n+'_unknown' for n in CELL_FEATURES],'isolation_features':CLEAN_FEATURES,'source':'Labeled v4 pattern and transition files; all records, no application allowlist','labels_used_as_features':False}
(HERE/'prepared/manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');pd.DataFrame(audit).to_csv(HERE/'dataset/input_audit.csv',index=False)
print(f'Prepared {ro:,} records and {eo:,} episodes.',flush=True)
