"""그림 7에 쓴 1.5배 축소 매칭의 원본 좌표를 저장한다."""
from pathlib import Path
import sys, csv
from collections import Counter
sys.dont_write_bytecode = True
root=Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments'))
import E1b
import shared as s
import numpy as np
g=s.gray(s.image(0))
other,T=s.test_pairs.downscaled_copy(g,1.5)
a,b=E1b.versions(g),E1b.versions(other)
data=[]
with (root/'results/harris/E1b/table.csv').open() as f:
    refs={r['active']:r for r in csv.DictReader(f) if r['pair']=='1.5x'}
for mode in ('','BC','ABC'):
    x,f=a[mode]
    y,h=b[mode]
    pairs=s.select(s.neighbors(f,h))
    ok=s.test_pairs.correct_matches(x,y,pairs,T)
    label=mode or 'base'
    assert (len(ok),int(sum(ok)))==(int(refs[label]['matches']),int(refs[label]['correct']))
    cells=set()
    for (i,j),flag in zip(pairs,ok):
        px,py=x[i]
        ux,uy=y[j]
        if flag: cells.add((int(px//160),int(py//180)))
        data.append([label,px,py,ux,uy,int(flag)])
    print(label,len(ok),int(sum(ok)),len(cells),'of 32 occupied cells')
with Path(__file__).with_name('locations.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['active','x','y','target_x','target_y','correct'])
    w.writerows(data)
