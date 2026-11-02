import pandas as pd, numpy as np, math, itertools, json
from pathlib import Path
P=Path(r'C:\Run\ut\Machine Learning\ReachU\data_mod.csv'); OUT=Path(__file__).resolve().parent / 'trajectory_results_network_accuracy'; OUT.mkdir(exist_ok=True)
d=pd.read_csv(P); assert d.step.is_unique and d.step.notna().all(); n=len(d)
t=pd.to_datetime(d.timestamp,errors='coerce'); d['time_invalid']=t.isna(); d['time_gap_prev_s']=t.diff().dt.total_seconds(); d['time_gap_next_s']=-t.diff(-1).dt.total_seconds(); d['time_order_issue']=((d.time_gap_prev_s<0)|(d.time_gap_next_s<0)|d.time_invalid); d['time_long_gap']=((d.time_gap_prev_s>3600)|(d.time_gap_next_s>3600)); d['rat_network_mismatch']=~(((d.rat_id==23)&(d.network=='5G'))|((d.rat_id==6)&(d.network=='4G')))
for c in ['cell_updated_flag','apn_name','device_interface_type','server','application_name','message_name']: d[c+'_missing']=d[c].isna()
def hav(a,b,c,e):
 a,b,c,e=map(np.radians,[a,b,c,e]); q=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((e-b)/2)**2; return 12742000*np.arcsin(np.sqrt(np.clip(q,0,1)))
def sep(a,b): return max(0.0, float(hav(a.lat,a.lon,b.lat,b.lon))-a.radius-b.radius)
# Provisional 4G uncertainty multiplier; source radius remains unchanged.
d['uncertainty_radius_multiplier']=np.where(d.network.eq('4G'),2.0,1.0)
d['effective_outer_radius_m']=d.outer_radius*d.uncertainty_radius_multiplier
# Split runs at network changes so their uncertainty treatment stays explicit.
d['episode_id']=(d.eci_nci.ne(d.eci_nci.shift()) | d.latitude.ne(d.latitude.shift()) | d.longitude.ne(d.longitude.shift()) | d.network.ne(d.network.shift())).cumsum()
e=d.groupby('episode_id',sort=True).agg(start_step=('step','first'),end_step=('step','last'),size=('step','size'),lat=('latitude','first'),lon=('longitude','first'),radius=('effective_outer_radius_m','max'),start=('timestamp','first'),end=('timestamp','last'),cell=('eci_nci','first')).reset_index(); e['start']=pd.to_datetime(e.start,errors='coerce'); e['end']=pd.to_datetime(e.end,errors='coerce'); e['duration_s']=(e.end-e.start).dt.total_seconds(); E=list(e.itertuples(index=False)); N=len(E)
features=[]
for i,a in enumerate(E):
 prev=E[i-1] if i else None; nex=E[i+1] if i+1<N else None
 def dist(x,y): return float(hav(x.lat,x.lon,y.lat,y.lon)) if x and y else np.nan
 dp=dist(a,prev); dn=dist(a,nex); sp=sep(a,prev) if prev else np.nan; sn=sep(a,nex) if nex else np.nan
 before=E[max(0,i-4):i]; after=E[i+1:i+5]; bs=sum(sep(a,b)==0 for b in before); ass=sum(sep(a,b)==0 for b in after)
 bridge=any(sep(b,c)==0 for b in before for c in after); nearbridge=(sep(prev,nex)==0) if prev and nex else False
 # Evidence for an excursion: surrounded by a geographically coherent area, distinct from it on both sides.
 isolated=bool(prev and nex and sp>500 and sn>500 and nearbridge)
 multi=any(sep(b,c)==0 and sep(a,b)>500 and sep(a,c)>500 for b in before for c in after)
 # Large inconsistent jump without spatial return is uncertain, including at file boundaries.
 bigprev=bool(prev and sp>10000); bignext=bool(nex and sn>10000)
 dtp=(a.start-prev.end).total_seconds() if prev and pd.notna(a.start) and pd.notna(prev.end) else np.nan
 dtn=(nex.start-a.end).total_seconds() if nex and pd.notna(a.end) and pd.notna(nex.start) else np.nan
 vp=sp/dtp*3.6 if dtp>0 else np.nan; vn=sn/dtn*3.6 if dtn>0 else np.nan
 # Undefined timing is uncertain, not evidence that a jump is physically impossible.
 badprev=bigprev and (not np.isfinite(vp) or vp>250); badnext=bignext and (not np.isfinite(vn) or vn>250)
 excursion=isolated or multi
 plausible_return=excursion and np.isfinite(vp) and np.isfinite(vn) and vp<=250 and vn<=250
 suspicious=(excursion and not plausible_return) or badprev or badnext
 reason=('return_excursion_timing_uncertain' if excursion and not plausible_return else 'large_jump_timing_uncertain' if badprev or badnext else 'return_time_plausible' if plausible_return else 'long_jump_time_plausible' if bigprev or bignext else 'no_strong_spatial_conflict')
 conf='low'
 features.append(dict(episode_id=a.episode_id,episode_size=a.size,episode_duration_s=a.duration_s,prev_center_distance_m=dp,next_center_distance_m=dn,prev_min_separation_m=sp,next_min_separation_m=sn,prev_area_overlap=(sp==0) if prev else None,next_area_overlap=(sn==0) if nex else None,prev_episode_gap_s=dtp,next_episode_gap_s=dtn,prev_min_speed_kmh=vp,next_min_speed_kmh=vn,support_before_4=bs,support_after_4=ass,return_bridge_4=bridge,isolated_return=isolated,repeated_excursion=bool(excursion and a.size>1),large_spatial_discontinuity=bigprev or bignext,suspicious=suspicious,confidence=conf,reason=reason))
f=pd.DataFrame(features)
# A -> B -> A -> B: preserve the new location if the first B is reachable
# from the earlier A, the B observations are near in time, and the last B
# has repeated observations. The intervening A remains a suspicious return.
f['supported_transition']=False
for i in range(3,N):
 a,b,old,new=E[i-3:i+1]
 gap=(b.start-a.end).total_seconds() if pd.notna(b.start) and pd.notna(a.end) else np.nan
 span=(new.start-b.start).total_seconds() if pd.notna(new.start) and pd.notna(b.start) else np.nan
 speed=sep(a,b)/gap*3.6 if gap>0 else np.nan
 if (new.size>=2 and sep(a,old)==0 and sep(b,new)==0 and sep(a,b)>500
     and np.isfinite(speed) and speed<=250 and 0<=span<=60):
  for j in (i-2,i):
   f.loc[j,'supported_transition']=True
   f.loc[j,'suspicious']=False
   f.loc[j,'reason']='supported_transition_aba_b'
   f.loc[j,'confidence']='low'
f=pd.DataFrame(f); d=d.merge(f,on='episode_id',validate='many_to_one',sort=False)
d['time_spatial_disagreement']=((d.prev_min_speed_kmh>250)|(d.next_min_speed_kmh>250)) & (~d.isolated_return) & (~d.return_bridge_4)
d['time_speed_undefined']=((d.prev_episode_gap_s<=0)|(d.next_episode_gap_s<=0))
d['time_unreliable_proxy']=d.time_order_issue|d.time_spatial_disagreement|d.time_speed_undefined
assert len(d)==n and d.step.is_unique and d.suspicious.notna().all()
kept=d.loc[~d.suspicious].copy()
for col in ['step','latitude','longitude','timestamp']:
 kept['prev_retained_'+col]=kept[col].shift()
d=d.merge(kept[['step','prev_retained_step','prev_retained_latitude','prev_retained_longitude','prev_retained_timestamp']],on='step',how='left',validate='one_to_one',sort=False)
d.to_csv(OUT/'labeled_trajectory.csv',index=False)
kept.to_csv(OUT/'retained_trajectory.csv',index=False)
# 10-second coverage only for observed bins; no assumption of a measurement in empty intervals.
d['bin10']=t.dt.floor('10s'); b=d.groupby('bin10').agg(records=('step','size'),kept=('suspicious',lambda x:(~x).sum()),time_uncertain=('time_unreliable_proxy','max')); b['all_suspicious']=b.kept.eq(0); b.to_csv(OUT/'coverage_10_seconds.csv')
# Chronological 70/30 split. Candidate selection uses labels only in the training block.
split=int(n*.7); train=d.iloc[:split]; test=d.iloc[split:]; cols=['rat_id','network','cell_updated_flag','device_interface_type','server','application_name','message_name','apn_name','rat_network_mismatch']; candidates=[]
for c in cols:
 vals=train[c].fillna('<missing>').astype(str)
 for v,count in vals.value_counts().items():
  if count>=25: candidates.append(((c,str(v)),))
# Combinations of top single filters, selected by train precision with minimum support.
def mask(data,rule):
 m=pd.Series(True,index=data.index)
 for c,v in rule: m &= data[c].fillna('<missing>').astype(str).eq(v)
 return m
def stats(data,rule):
 m=mask(data,rule); y=data.suspicious; tp=int((m&y).sum()); fp=int((m&~y).sum()); return {'matched':int(m.sum()),'suspicious_removed':tp,'not_suspicious_removed':fp,'precision':tp/int(m.sum()) if m.sum() else np.nan,'suspicious_recall':tp/int(y.sum()) if y.sum() else np.nan}
singles=sorted(candidates,key=lambda r:(stats(train,r)['precision'],stats(train,r)['matched']),reverse=True)[:35]
for a,b2 in itertools.combinations(singles,2):
 if a[0][0]!=b2[0][0]:
  rule=a+b2
  if stats(train,rule)['matched']>=25: candidates.append(rule)
rows=[]
for rule in candidates:
 tr=stats(train,rule)
 if tr['matched']<25: continue
 te=stats(test,rule); rows.append({'rule':' AND '.join(f'{c}={v}' for c,v in rule),**{'train_'+k:v for k,v in tr.items()},**{'test_'+k:v for k,v in te.items()}})
filters=pd.DataFrame(rows).sort_values(['train_precision','train_matched'],ascending=False); filters.to_csv(OUT/'candidate_filters.csv',index=False)
# Reproducible stratified audit sample, with explicit provisional judgments for human review.
parts=[]
for label,mask2 in [('isolated_return',d.isolated_return),('repeated_excursion',d.repeated_excursion),('large_jump',d.large_spatial_discontinuity),('overlap',d.prev_area_overlap.eq(True)),('long_gap',d.time_long_gap),('time_uncertain',d.time_unreliable_proxy),('other',~d.suspicious)]:
 sample=d[mask2].sample(n=min(8,int(mask2.sum())),random_state=19).copy(); sample.insert(0,'review_stratum',label); parts.append(sample)
review=pd.concat(parts).drop_duplicates('step'); review['review_verdict']='not independently reviewed'; review.to_csv(OUT/'review_sample.csv',index=False)
summary={'rows':n,'episodes':N,'suspicious':int(d.suspicious.sum()),'not_suspicious':int((~d.suspicious).sum()),'reasons':d.reason.value_counts().to_dict(),'time_uncertain':int(d.time_unreliable_proxy.sum()),'observed_10s_bins':len(b),'bins_all_suspicious':int(b.all_suspicious.sum()),'bins_time_uncertain':int(b.time_uncertain.sum()),'split_step':int(test.step.iloc[0]),'train_suspicious':int(train.suspicious.sum()),'test_suspicious':int(test.suspicious.sum()),'review_rows':len(review)}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2)); print(filters.head(8).to_string(index=False))
