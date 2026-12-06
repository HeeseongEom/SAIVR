# SPDX-License-Identifier: Apache-2.0
# SAIVR release refactoring, December 2026; see NOTICE.
"""Evaluate stored CT-FineBench answers with the paper's chest finding rules."""
import argparse, collections, csv, json
from pathlib import Path
import numpy as np
from .finding_errors import classify, LEX

def analyze(cases, bootstrap=10000, seed=20261124):
    rows=[]; seen=set()
    for c in cases:
        cid=str(c['id']);patient=str(c['patient_id'])
        if cid in seen:raise ValueError(f'Duplicate case ID: {cid}')
        seen.add(cid)
        if c.get('status','ok') not in ('ok','not_applicable'):
            raise ValueError(f'Incomplete CT-FineBench case: {cid}')
        for qi,it in enumerate(c.get('items',[])):
            q=it['question']
            if q[1]!='abnormal' or str(q[3]).strip().lower()!='yes':continue
            if q[0] not in LEX:
                raise ValueError(f'No validated paper lexicon for {q[0]!r}; do not silently discard this finding')
            answer=it['answer']['value']
            if not isinstance(answer,str):raise ValueError(f'Missing extractor result: {cid}/{qi}')
            rows.append(dict(id=cid,patient_id=patient,qindex=qi,finding=q[0],**classify(answer,c['report'],q[0])))
    if not rows:raise ValueError('No reference-positive finding-existence questions')
    categories=('correct','omission','false_negation','unclear')
    counts=collections.Counter(r['category'] for r in rows)
    patients=sorted({r['patient_id'] for r in rows});ix={p:i for i,p in enumerate(patients)}
    matrix=np.zeros((len(patients),4),dtype=int)
    for r in rows:matrix[ix[r['patient_id']],categories.index(r['category'])]+=1
    rng=np.random.default_rng(seed);samples=[]
    for _ in range(bootstrap):
        v=matrix[rng.integers(0,len(patients),len(patients))].sum(0);samples.append(v/v.sum())
    stats={k:dict(count=counts[k],rate=counts[k]/len(rows)) for k in categories}
    if samples:
        ci=np.quantile(samples,[.025,.975],axis=0)
        for j,k in enumerate(categories):stats[k]['ci95']=ci[:,j].tolist()
    return dict(n_questions=len(rows),n_examinations=len({r['id'] for r in rows}),
                n_patients=len(patients),bootstrap=bootstrap,seed=seed,categories=stats),rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,help='JSONL: id, patient_id, report, items (CT-FineBench question/answer schema)')
    p.add_argument('--output',required=True);p.add_argument('--bootstrap',type=int,default=10000)
    p.add_argument('--seed',type=int,default=20261124)
    a=p.parse_args()
    if a.bootstrap<0:p.error('bootstrap must be nonnegative')
    cases=[json.loads(l) for l in Path(a.input).read_text().splitlines() if l.strip()]
    result,rows=analyze(cases,a.bootstrap,a.seed)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    (out/'items.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
