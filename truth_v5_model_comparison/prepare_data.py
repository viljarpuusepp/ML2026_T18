"""Prepare all 23 newer V5 trajectories, with independently tracked V3 labels."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from prepare_features import compile_v1
ROOT=Path(r'C:\Run\ut\Machine Learning\ReachU');HERE=Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
LABELS=ROOT/'Labeled v5';OLD=ROOT/'teammate_v4_unsupervised'
RAW=['step','rat_id','eci_nci','network','latitude','longitude','indoor','geometry_type','start_angle','end_angle','outer_radius','inner_radius','cell_updated_flag','device','tac','device_interface_type','server','application_name','message_name','celltype_name','apn_name']
def h(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def parse(s,nullable=False):
 x=s.astype('string').str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False})
 if not nullable and x.isna().any():raise ValueError('Missing or invalid decision')
 return x
manifest=json.loads((OLD/'prepared/manifest.json').read_text(encoding='utf8'));z=np.load(OLD/'prepared/features.npz')
if (HERE/'dataset').exists() or (HERE/'prepared').exists():raise FileExistsError('Use a clean output directory')
(HERE/'dataset/sources').mkdir(parents=True);(HERE/'prepared').mkdir();ys=[];manual=[];v3truth=[];v1=[];reach=[];audit=[];v1_code=compile_v1()
for i,b in enumerate(manifest['boundaries']):
 name=b['trajectory_id'];a,c=b['row_start'],b['row_end'];src=LABELS/name/(name+'_labeled.csv');old=OLD/'dataset/sources'/f'{name}.csv'
 d=pd.read_csv(src,low_memory=False);previous=pd.read_csv(old,low_memory=False)
 if len(d)!=c-a or not np.array_equal(d.step.to_numpy(),z['row_step'][a:c]) or not d.step.is_unique:raise ValueError(f'{name}: step alignment failed')
 try:pd.testing.assert_frame_equal(d[RAW].reset_index(drop=True),previous[RAW].reset_index(drop=True),check_dtype=False,check_exact=False,atol=1e-7,rtol=0)
 except AssertionError as e:raise ValueError(f'{name}: raw feature/source mismatch') from e
 t1=pd.to_datetime(d.timestamp,utc=True,format='mixed',errors='coerce');t2=pd.to_datetime(previous.timestamp,utc=True,format='mixed',errors='coerce')
 if not (t1.eq(t2)|(t1.isna()&t2.isna())).all():raise ValueError(f'{name}: timestamp mismatch')
 y=parse(d.suspicious).to_numpy(dtype=bool);has_v3=parse(d.v3_label_available).to_numpy(dtype=bool);oldtruth=parse(d.v3_suspicious,nullable=True)
 if oldtruth[has_v3].isna().any() or oldtruth[~has_v3].notna().any():raise ValueError(f'{name}: invalid v3 availability')
 v4=parse(d.v4_pattern_suspicious).to_numpy(dtype=bool);v3known=oldtruth.fillna(False).to_numpy(dtype=bool)
 if not np.array_equal(y,v3known|v4):raise ValueError(f'{name}: V5 union mismatch')
 if not np.array_equal(has_v3,z['v3_available'][a:c]) or not np.array_equal(v3known,z['v3_truth'][a:c]):raise ValueError(f'{name}: V3 reference mismatch')
 # Keep V3 manual-reference outcomes distinct from the V5 union target.
 ismanual=z['v3_manual'][a:c].astype(bool)
 d['truth_v5_suspicious']=y;d['v3_direct_manual']=ismanual;d['trajectory_id']=name
 d.to_csv(HERE/'dataset/sources'/f'{name}.csv',index=False)
 ys.append(y);manual.append(ismanual);v3truth.append(v3known)
 keep=d.cell_updated_flag.isna()&d.apn_name.ne('ims');reach.append((~keep).to_numpy(dtype=bool))
 tmp=HERE/'prepared/_v1_input.csv';d.drop(columns=['suspicious'],errors='ignore').to_csv(tmp,index=False);scope={'INPUT_PATH':tmp,'SCRATCH':HERE/'prepared'}
 try:exec(v1_code,scope)
 finally:tmp.unlink(missing_ok=True)
 d1=scope['d']
 if d1.step.tolist()!=d.step.tolist():raise ValueError(f'{name}: V1 changed row order')
 v1.append(d1.suspicious.to_numpy(dtype=bool))
 audit.append({'trajectory':name,'records':len(d),'v5_suspicious':int(y.sum()),'v3_available':int(has_v3.sum()),'v3_direct_manual':int(ismanual.sum()),'v3_direct_manual_suspicious':int((ismanual&v3known).sum()),'v4_suspicious':int(v4.sum()),'v5_sha256':h(src),'v4_feature_source_sha256':h(old)})
 print(f'{i+1}/{len(manifest["boundaries"])} {name}: {len(d):,} records',flush=True)
arrays={key:z[key] for key in ['episode_x','isolation_x','episode_group','row_episode','row_group','row_step']};arrays['truth']=np.concatenate(ys);arrays['manual']=np.concatenate(manual);arrays['v3_truth']=np.concatenate(v3truth);arrays['v1']=np.concatenate(v1);arrays['truth_v1']=arrays['v1'];arrays['reachu']=np.concatenate(reach)
np.savez(HERE/'prepared/features.npz',**arrays)
manifest['truth_reference']='truth_v5_suspicious';manifest['feature_source']='teammate_v4_unsupervised after checking all feature inputs';manifest['first_dataset_excluded']=True;manifest['application_filter']='none';manifest['v4_feature_arrays_sha256']=h(OLD/'prepared/features.npz');(HERE/'prepared/manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
pd.DataFrame(audit).to_csv(HERE/'dataset/input_audit.csv',index=False)
print('Prepared',len(arrays['truth']),'records;',int(arrays['truth'].sum()),'V5 suspicious;',int(arrays['manual'].sum()),'V3 direct-manual reference records.',flush=True)
