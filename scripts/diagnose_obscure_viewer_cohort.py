"""Validation-only cohort diagnostic; no tag data, no model tuning."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

def run(path):
    # Read only user IDs to reconstruct the frozen v2 assignment.
    users=set()
    for chunk in pd.read_csv(path,usecols=["userId"],chunksize=1_000_000):
        users.update(map(int,chunk.userId.unique()))
    users=sorted(users,key=lambda u:(hashlib.sha256(f"42:{u}".encode()).hexdigest(),u))
    a,b=len(users)*70//100,len(users)*85//100
    train,val=set(users[:a]),set(users[a:b])
    counts={}
    validation=[]
    # Source contains all users; only train and validation rows are retained/used.
    for chunk in pd.read_csv(path,usecols=["userId","movieId","rating"],dtype={"userId":"int32","movieId":"int32","rating":"float32"},chunksize=1_000_000):
        for movie,n in chunk.loc[chunk.userId.isin(train),"movieId"].value_counts().items():
            counts[int(movie)]=counts.get(int(movie),0)+int(n)
        validation.append(chunk.loc[chunk.userId.isin(val)].copy())
    counts=pd.Series(counts,dtype="int64")
    cutoff=float(counts[counts>=3].median())
    gems=set(counts[(counts>=1)&(counts<=cutoff)].index)
    frame=pd.concat(validation,ignore_index=True)
    frame["popularity"]=frame.movieId.map(counts).fillna(0).astype("int64")
    frame["gem"]=frame.movieId.isin(gems)
    favorites=frame.loc[frame.rating>=4].sort_values(["userId","popularity","movieId"])
    groups=favorites.groupby("userId",sort=False)
    hidden=favorites.loc[groups.cumcount() < (groups.userId.transform("size")*2//5)]
    # Select cohorts from visible data only, before looking at target eligibility.
    visible=frame.drop(index=hidden.index)
    visible_gems=visible.loc[visible.gem].groupby("userId").size()
    visible_loved_gems=visible.loc[visible.gem & (visible.rating>=4)].groupby("userId").size()
    profile=pd.DataFrame(index=sorted(val))
    profile["visible_gems"]=visible_gems.reindex(profile.index,fill_value=0)
    profile["visible_loved_gems"]=visible_loved_gems.reindex(profile.index,fill_value=0)
    cohorts={str(t):profile.index[profile.visible_gems>=t] for t in [0,1,3,5,10]}
    targets=hidden.loc[hidden.gem].groupby("userId").size().reindex(profile.index,fill_value=0)
    rows=[]
    for t,ids in cohorts.items():
        x=targets.loc[ids]
        rows.append({"minimum_visible_obscure_ratings":int(t),"customers":len(ids),"eligible_customers":int((x>0).sum()),"eligible_fraction":float((x>0).mean()) if len(x) else None,"eligible_hidden_favorites":int(x.sum())})
    report={"train_users":len(train),"validation_users":len(val),"cutoff":cutoff,"candidate_pool":len(gems),"cohorts":rows,"test_outcomes_used":False,"notes":"Reconstructs v4 validation masking from recorded decision; source CSV includes test rows but they are discarded. No test masks, recommendation ranking or accuracy estimate."}
    print(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ratings",type=Path,default=Path("data/ml-32m/ratings.csv"))
    args=parser.parse_args()
    run(args.ratings)
