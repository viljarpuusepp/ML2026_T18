import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = pd.read_pickle("data/oof.pkl")
NAMES = {"v1":"Truth v1 rules","reachu":"ReachU attribute filter",
 "rare_cluster_default":"Rare cluster (default 5%)","rare_cluster_tuned":"Rare cluster (tuned)",
 "isolation_forest_default":"Isolation Forest (default)","isolation_forest_tuned":"Isolation Forest (tuned)",
 "knn_tuned":"KNN (tuned)","random_forest_tuned":"Random forest (tuned)"}
M = list(NAMES)
flag = {m: D[m if m in ("v1","reachu") else m].to_numpy(bool) for m in M}
y = D.y.to_numpy(bool); man = D.manual.to_numpy(bool); traj = D.traj.to_numpy()

def conf(yy, p):
    tp=int((yy&p).sum()); fp=int((~yy&p).sum()); fn=int((yy&~p).sum()); tn=int((~yy&~p).sum())
    P = tp/(tp+fp) if tp+fp else np.nan; Rc = tp/(tp+fn) if tp+fn else np.nan
    F = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,precision=P,recall=Rc,f1=F,flagged_share=(tp+fp)/len(yy))
# 1) pooled
rows=[]
for scope, mask in [("labeled_only", man), ("labeled_only_excl_6621", man & (D.tid!="e_6621_SC_1_128").to_numpy()), ("all_records", np.ones(len(D),bool))]:
    for m in M: rows.append(dict(scope=scope, method=m, **conf(y[mask], flag[m][mask])))
pooled = pd.DataFrame(rows); pooled.to_csv("results/pooled_metrics.csv", index=False)
# 2) per trajectory (labeled rows)
rows=[]
for t, d in D[man].groupby("tid"):
    yy=d.y.to_numpy(bool)
    for m in M: rows.append(dict(tid=t, method=m, n=len(d), positives=int(yy.sum()), **conf(yy, d[m].to_numpy(bool))))
per = pd.DataFrame(rows); per.to_csv("results/per_trajectory_metrics.csv", index=False)
# 3) event level: events = runs of consecutive suspicious rows (by step); alert = run of flagged rows
def runs(b):
    b = np.concatenate([[0], b.astype(int), [0]]); d = np.diff(b)
    return np.flatnonzero(d==1), np.flatnonzero(d==-1)   # [s,e)
rows=[]
for m in M:
    ev=det=al=alhit=0; per_traj=[]
    for t, d in D.groupby("traj", sort=False):
        d = d.sort_values("step"); yy=d.y.to_numpy(bool); ff=d[m].to_numpy(bool)
        s,e = runs(yy); ev+=len(s); det+=sum(ff[a:b].any() for a,b in zip(s,e))
        s2,e2 = runs(ff); al+=len(s2); alhit+=sum(yy[a:b].any() for a,b in zip(s2,e2))
    rows.append(dict(method=m, events=ev, events_detected=det, event_recall=det/ev, alerts=al, alerts_hitting_event=alhit, alert_precision=alhit/al if al else np.nan))
ev = pd.DataFrame(rows); ev.to_csv("results/event_level_metrics.csv", index=False)
# 4) cluster bootstrap over trajectories (labeled rows)
rng = np.random.RandomState(7); B=2000
cnt = {m: np.array([[ (y&flag[m]&man&(traj==t)).sum(), (~y&flag[m]&man&(traj==t)).sum(), (y&~flag[m]&man&(traj==t)).sum()] for t in np.unique(traj)]) for m in M}
T = len(np.unique(traj)); boots={m:[] for m in M}
for _ in range(B):
    idx = rng.randint(0,T,T)
    for m in M:
        tp,fp,fn = cnt[m][idx].sum(0); boots[m].append((tp/(tp+fp) if tp+fp else np.nan, tp/(tp+fn) if tp+fn else np.nan, 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan))
rows=[]
for m in M:
    a=np.array(boots[m]); lo=np.nanpercentile(a,2.5,axis=0); hi=np.nanpercentile(a,97.5,axis=0)
    rows.append(dict(method=m, **{f"{k}_lo":lo[i] for i,k in enumerate(["precision","recall","f1"])}, **{f"{k}_hi":hi[i] for i,k in enumerate(["precision","recall","f1"])}))
ci = pd.DataFrame(rows); ci.to_csv("results/bootstrap_ci_trajectory_level.csv", index=False)
# summary table
P = pooled[pooled.scope=="labeled_only"].set_index("method")
summ = pd.DataFrame({"method":[NAMES[m] for m in M]}).assign(
  TP=[P.loc[m,"TP"] for m in M], FP=[P.loc[m,"FP"] for m in M], FN=[P.loc[m,"FN"] for m in M],
  precision=[P.loc[m,"precision"] for m in M], recall=[P.loc[m,"recall"] for m in M], f1=[P.loc[m,"f1"] for m in M],
  f1_ci=[f"{ci.set_index('method').loc[m,'f1_lo']:.3f}-{ci.set_index('method').loc[m,'f1_hi']:.3f}" for m in M],
  flagged_share=[P.loc[m,"flagged_share"] for m in M],
  f1_excl_6621=[pooled[(pooled.scope=="labeled_only_excl_6621")&(pooled.method==m)].f1.iloc[0] for m in M],
  event_recall=[ev.set_index("method").loc[m,"event_recall"] for m in M],
  alert_precision=[ev.set_index("method").loc[m,"alert_precision"] for m in M])
summ.to_csv("results/summary_table.csv", index=False)
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
print(summ.round(3).to_string(index=False)); print(ev.round(3).to_string(index=False))
print("prevalence labeled:", y[man].mean())
# charts
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
col = {"v1":"#0072B2","reachu":"#999999","rare_cluster_default":"#E69F00","rare_cluster_tuned":"#D55E00","isolation_forest_default":"#CC79A7","isolation_forest_tuned":"#882255","knn_tuned":"#009E73","random_forest_tuned":"#56B4E9"}
c = ci.set_index("method"); fig, ax = plt.subplots(figsize=(8,4.5))
order = summ.sort_values("f1").index
labs=[M[i] for i in order]
for k,m in enumerate(labs):
    f=P.loc[m,"f1"]; ax.barh(k, f, color=col[m], height=0.6)
    ax.plot([c.loc[m,"f1_lo"], c.loc[m,"f1_hi"]],[k,k], color="#333", lw=1.5)
    ax.text(max(f, c.loc[m,"f1_hi"])+0.01, k, f"{f:.2f}", va="center")
ax.set_yticks(range(len(labs))); ax.set_yticklabels([NAMES[m] for m in labs])
ax.set_xlabel("F1 vs v3 labels (pooled, out-of-fold; whiskers: 95% bootstrap over trajectories)")
ax.set_title("Agreement with v3 labels, labeled records only", loc="left"); fig.tight_layout(); fig.savefig("results/f1_by_method.png", dpi=200); plt.close(fig)
# per-trajectory F1 heatmap for main methods
H = per[per.positives>0].pivot(index="tid", columns="method", values="f1")[["v1","rare_cluster_tuned","isolation_forest_tuned","knn_tuned","random_forest_tuned","reachu"]]
pos_by = per[per.method=="v1"].set_index("tid").positives
H = H.loc[pos_by[H.index].sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(8,6)); im=ax.imshow(H.fillna(0).values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(H.shape[1])); ax.set_xticklabels([NAMES[m].replace(" (","\n(") for m in H.columns], fontsize=7)
ax.set_yticks(range(len(H))); ax.set_yticklabels([f"{t[2:6]} ({int(pos_by[t])} pos)" for t in H.index], fontsize=8)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v=H.values[i,j]; ax.text(j,i,"–" if np.isnan(v) else f"{v:.2f}",ha="center",va="center",fontsize=7,color="white" if v>0.6 else "#222")
ax.set_title("F1 per trajectory (trajectories with positives)", loc="left"); fig.tight_layout(); fig.savefig("results/f1_per_trajectory.png", dpi=200); plt.close(fig)
# precision vs recall scatter
fig, ax = plt.subplots(figsize=(6.5,5))
for m in M:
    ax.scatter(P.loc[m,"recall"], P.loc[m,"precision"], s=70, color=col[m], zorder=3, edgecolor="white")
    ax.annotate(NAMES[m], (P.loc[m,"recall"], P.loc[m,"precision"]), xytext=(5,4), textcoords="offset points", fontsize=7)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.axhline(y[man].mean(), color="#bbb", ls="--", lw=1); ax.text(0.01, y[man].mean()*1.05, "prevalence (random flagging)", fontsize=7, color="#777")
ax.set_title("Precision vs recall (pooled, labeled records)", loc="left"); fig.tight_layout(); fig.savefig("results/precision_recall.png", dpi=200); plt.close(fig)
