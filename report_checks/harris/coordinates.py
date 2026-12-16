"""Verify the report's correspondence data and export the plotted coordinates.
Run from the project root. Only coordinates/ within this verification directory is updated.
"""
import sys, csv
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent

exp = root/'experiments'
sys.path.insert(0,str(exp))
import shared as s
import trials


def rows(name):
    with (root/'results'/'harris'/name).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def dump(name,headers,data):
    path=out/'coordinates'
    path.mkdir(exist_ok=True)
    with (path/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(headers.split())
        w.writerows(data)
def main():
    x,y,nn=s.adjacent(2, "harris")
    report=[]
    for label in ('0.6','0.75','0.9'):
        i,j=s.select(nn,float(label)).T
        u,v=x[i],y[j]
        n,t,ids,mask,found=next(trials.models(u,v,s.SEED+2))
        row=next(r for r in rows('E2/table.csv') if r['pair']=='2-3' and r['ratio']==label)
        assert (len(u),mask.sum())==(int(row['matches']),int(row['inliers']))
        ratio=nn[1][i,0]/nn[1][i,1]
        ref=s.error(s.model(2, "harris")[0],u,v)
        report.extend(np.column_stack([np.full(len(i),float(label)),u,v,mask.astype(int),ratio,ref]))
    dump('fig08','threshold x y target_x target_y inlier ratio baseline_error',report)
    print('E2',len(report),flush=True)
    H=s.read_json(root/'results/harris/E3/models.json')['0-1']
    checkpoint=np.array(s.marks()[0]['0-1'],float)
    pts=[checkpoint]
    for fit in ('sample','refit'):
        projected=s.project(np.array(H[fit+'_normalized']),checkpoint[:,:2])
        errs=np.linalg.norm(projected-checkpoint[:,2:],axis=1)
        ref=[float(r['px']) for r in rows('E3/errors.csv') if r['pair']=='0-1' and r['coordinates']=='normalized' and r['fit']==fit]
        assert np.allclose(ref,errs)
        pts.extend((projected,errs))
    dump('fig09','source_x source_y manual_x manual_y sample_x sample_y sample_error refit_x refit_y refit_error',np.column_stack(pts))
    print('E3',np.column_stack(pts)[0],flush=True)
    lookup={(row['pair'],int(row['seed']),int(row['iterations'])):int(row['inliers']) for row in rows('E4/runs.csv') if int(row['tau_px'])==3}
    for pair in (0,1):
        src,dst=s.matched(pair, "harris")
        counts={n:np.zeros(len(src),int) for n in (20,100,500)}
        for seed in range(42,52):
            for n,t,ids,mask,found in trials.models(src,dst,seed,[20,100,500],[3]):
                assert lookup[(s.PAIRS[pair],seed,n)]==mask.sum()
                counts[n]+=mask
        dump('fig10_'+str(pair),'x y target_x target_y votes20 votes100 votes500',np.column_stack([src,dst,*counts.values()]))
        print('E4',pair,[int(sum(v>=8)) for v in counts.values()],flush=True)
    marks=s.read_json(root/'data/points/interval_points.json')
    if not (root/"results/harris/E7/transforms.json").exists():
        raise FileNotFoundError("먼저 E7을 실행하세요.")
    model=s.read_json(root/'results/harris/E7/transforms.json')
    saved=rows('E7/landmark_errors.csv')
    ref=np.array(marks['360'])
    obs=np.array(marks['720'])
    values=[]
    for interval in [5,15,30,60]:
        dat=model[str(interval)]
        M=np.array(dat['to360'][dat['ids'].index(720)])
        pred=s.project(M,obs)
        err=np.linalg.norm(pred-ref,axis=1)
        original=[float(r['px']) for r in saved if int(r['end'])==720 and int(r['step'])==interval]
        assert np.allclose(err,original)
        for k in range(len(obs)):
            values.append([interval,k+1,*ref[k],*obs[k],*pred[k],err[k]])
        print('E7',interval,(pred-ref).round(2).tolist(),flush=True)
    dump('fig13','interval point manual_x manual_y frame720_x frame720_y predicted_x predicted_y error',values)
if __name__=='__main__': main()
