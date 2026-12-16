"""Set 1 기본 모델의 검증점 오차 및 E8에서 분모 검사를 생략한 대조값을 계산한다."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write(path,columns,values):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(columns)
        writer.writerows(values)

def check(root,detector="sift"):
    here=Path(__file__).resolve().parent
    if detector == 'harris': here=here/'harris'
    result=read(root/'results/panorama'/detector/'summary.json')
    marks=read(root/'data/points/checkpoints.json')
    data=[]
    for item in result['pairs']:
        key='-'.join(map(str,item['pair']))
        xy=np.asarray(marks[key],dtype=float)
        assert xy.shape==(5,4)
        pred=np.column_stack([xy[:,:2],np.ones(5)])@np.asarray(item['H_to_next']).T
        errors=np.linalg.norm(pred[:,:2]/pred[:,2:]-xy[:,2:],axis=1)
        data.extend((key,k+1,dist) for k,dist in enumerate(errors))
    write(here/'set1_errors.csv',['pair','point','error_px'],data)
    values=[d[-1] for d in data]
    print('Set 1 mean, median',np.mean(values),np.median(values))

    hs=np.asarray(result['H_to_reference'])
    corners=np.array([[0,0,1],[1279,0,1],[1279,719,1],[0,719,1]])
    record=[]
    for ref in [0,1]:
        for i,h in enumerate(hs):
            # 각 프레임에서 같은 기준계로의 행렬을 이용해 새 기준계로 옮긴다.
            m=np.linalg.inv(hs[ref])@h
            p=corners@m.T
            z=p[:,2]
            x,y=(p[:,:2]/z[:,None]).T
            unchecked=abs(x @ np.roll(y,-1) - y @ np.roll(x,-1))/(2*1279*719)
            checked=float('inf') if z.min()<=0<=z.max() else unchecked
            record.append([ref,i,z.min(),z.max(),unchecked,checked])
            print('Reference, frame, unchecked, checked',ref,i,unchecked,checked)
    write(here/'E8_denominator.csv',['reference','frame','min_z','max_z','unchecked_ratio','checked_ratio'],record)

if __name__=='__main__':
    args=[v for v in sys.argv[1:] if v!='--harris']
    check(Path(args[0]).resolve() if args else Path(__file__).resolve().parents[1], 'harris' if '--harris' in sys.argv else 'sift')
