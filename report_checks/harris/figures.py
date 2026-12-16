"""Harris 기준 그림 8~15. 먼저 coordinates.py로 실험 좌표를 검산한다."""
import sys, os, csv, json
from pathlib import Path
sys.dont_write_bytecode=True
out=Path(__file__).resolve().parent
root=out.parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(root/'experiments/.cache/plot'))
import numpy as np
import cv2
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.font_manager import FontProperties,findfont
from matplotlib.patches import ConnectionPatch
from matplotlib.lines import Line2D
sys.path[:0]=[str(root/'pipeline'),str(root)]
from warping import inverse_warp
def font():
    if 'NANUM_FONT' in os.environ: return os.environ['NANUM_FONT']
    try:
        return findfont('NanumGothic',fallback_to_default=False)
    except ValueError:
        matches=list(Path('/System/Library/AssetsV2/com_apple_MobileAsset_Font8').glob('*/AssetData/NanumGothic.ttc'))
        if matches: return str(matches[0])
        raise RuntimeError("나눔고딕 파일 경로를 NANUM_FONT 환경변수에 지정하세요.")
F=FontProperties(fname=font())
mpl.rcParams.update({'axes.unicode_minus':False,'savefig.facecolor':'white','figure.facecolor':'white','text.antialiased':True,'path.simplify':False})
figs=Path(os.getenv('CV14_FIGURES', out/'figures'))
figs.mkdir(exist_ok=True)
exp=root/'experiments'
results=root/'results'/'harris'
ink='#1A272E'
gray='#45535C'
cyan='#51FBED'
orange='#FF8D53'
gold='#FFDE5E'
white='#FFFFFF'
dark='#0B1721'
def dat(name):
    return np.loadtxt(out/'coordinates'/('fig'+name+'.csv'),delimiter=',',skiprows=1,ndmin=2)
def photo(i):
    im=cv2.imread(str(root/'data'/'Set1_frames'/f'frame_{i:03d}.jpg'))
    assert im is not None
    return im[:,:,::-1].copy()
def movie(i):
    folder=root/'data'/'frames5'
    if (folder/'summary.json').exists():
        meta=json.loads((folder/'summary.json').read_text())
        idx=meta['selection']['chosen_src_frames'].index(i)
        image=cv2.imread(str(folder/f'frame_{idx:03d}.jpg'))
        if image is not None:return image[:,:,::-1].copy()
    raise FileNotFoundError('Please run E7 in the project to extract frames 360 and 720 first.')
def canvas(w,h):
    fig=plt.figure(figsize=(w/72,h/72),dpi=360)
    fig.W=w
    fig.H=h
    return fig
def finish(fig,n):
    path=figs/f'figure_{n:02d}.png'
    fig.savefig(path,dpi=360,pad_inches=0)
    plt.close(fig)
    print(path.name,flush=True)
def note(fig,x,y,text,size=8.6,weight=0.19,color=ink,align='left'):
    label=fig.text(x/fig.W,1-y/fig.H,text,fontsize=size,color=color,va='center',ha=align,fontproperties=F)
    if weight:label.set_path_effects([pe.withStroke(linewidth=weight,foreground=color)])
def shade(w=1.4,c=dark):
    return [pe.Stroke(linewidth=w,foreground=c),pe.Normal()]
def panel(fig,img,x,y,w,h,box=None,interpolation='antialiased'):
    hh,ww=img.shape[:2]
    if box is None: box=(-.5,-.5,ww-.5,hh-.5)
    a,b,c,d=box
    k=min(w/(c-a),h/(d-b))
    width,height=k*(c-a),k*(d-b)
    ax=fig.add_axes([(x+(w-width)/2)/fig.W,1-(y+(h+height)/2)/fig.H,width/fig.W,height/fig.H])
    ax.imshow(img,cmap='gray',vmin=0,vmax=255,interpolation=interpolation,origin='upper')
    ax.set_xlim(a,c)
    ax.set_ylim(d,b)
    ax.set_axis_off()
    return ax
def marker(ax,xy,col=cyan,size=3,style='o',stroke=.65,edge=.48,fill=False,z=5):
    p=np.array(xy).reshape(-1,2)
    if not len(p):return
    if style in ('x','+'):
        ax.plot(*p.T,ls='none',marker=style,markersize=size,mew=stroke+edge*1.9,color=dark,zorder=z-0.2)
    elif edge:
        ax.plot(*p.T,ls='none',marker=style,markersize=size,mew=stroke+edge*1.9,mec=dark,mfc='none',zorder=z-0.2)
    ax.plot(*p.T,ls='none',marker=style,markersize=size,mew=stroke,mec=col,mfc=col if fill else 'none',zorder=z)
def markkey(fig,x,y,label,style,col,fs=8):
    fig.add_artist(Line2D([x/fig.W],[1-y/fig.H],ls='None',marker=style,markersize=4.5,markeredgewidth=1.3,
                           markeredgecolor=col,markerfacecolor='none',transform=fig.transFigure))
    note(fig,x+6.4,y,label,fs,.15,gray)
def leader(ax,p,q,text,col,align='left',fs=7.7):
    dx=1 if align=='left' else -1
    ax.plot([p[0],q[0]],[p[1],q[1]],lw=.63,c=col,solid_capstyle='round',path_effects=shade(1.3),zorder=2)
    ax.annotate(text,q,xytext=(dx*2.4,0),textcoords='offset points',ha=align,va='center',
                color=col,fontsize=fs,fontproperties=F,path_effects=shade(1.85,'#080D14'),zorder=10)
def f8():
    fig=canvas(171,96.4)
    ax=panel(fig,photo(2),0,0,84,80,(415,0,1110,662))
    bx=panel(fig,photo(3),87,0,84,80,(0,0,695,662))
    m=dat('08')
    for xy in [(637,192),(572,315),(1004,471),(483,403)]:
        passed=xy!=(483,403)
        cond=0.75 if passed else 0.9
        row=m[(m[:,0]==cond)&np.all(m[:,1:3]==xy,axis=1)][0]
        assert (row[6]<.75)==passed and (row[5]==1)==passed
        a,b=row[1:3],row[3:5]
        col=cyan if passed else orange
        line=ConnectionPatch(a,b,'data','data',axesA=ax,axesB=bx,clip_on=False,lw=.95 if passed else 1.18,
            color=col,linestyle='solid' if passed else (0,(3,2)),path_effects=shade(1.8),zorder=4)
        fig.add_artist(line)
        for pix,elem in [(a,ax),(b,bx)]:
            marker(elem,pix,col,3.5 if passed else 4.3,'o' if passed else 'x',.83,.52,True)
    markkey(fig,12,89,'0.75 통과','o','#05776D',7.8)
    markkey(fig,83,89,'0.90에서 추가','x','#C14D1F',7.8)
    finish(fig,8)
def f9():
    row=dat('09')[0]
    fig=canvas(171,96.4)
    manual=row[2:4]
    sample=row[4:6]
    refit=row[7:9]
    ax=panel(fig,photo(1),0,0,171,96.4,(678,64,700,76.4),interpolation='nearest')
    for u,v in [(manual,sample),(sample,refit)]:
        ax.plot([u[0],v[0]],[u[1],v[1]],color='#FFFFFF',lw=.72,linestyle=(0,(1.3,1.3)),path_effects=shade(1.4))
    leader(ax,manual,(694,65.4),'수동 검증점',gold,'left',8.2)
    leader(ax,sample,(691,73.6),'4점 추정',cyan,'left',8.2)
    leader(ax,refit,(684.4,71.1),'재추정',orange,'right',8.2)
    marker(ax,manual,gold,8,'+',1.6,.65)
    marker(ax,sample,cyan,4.5,'o',1.3,.7)
    marker(ax,refit,orange,4.5,'^',1.3,.7)
    finish(fig,9)
def f10():
    fig=canvas(171,96.4)
    m=dat('10_1')
    for i,idx in enumerate((4,6)):
        x=i*87.5
        note(fig,x+42,6.9,('20회','500회')[i],8.4,.23,ink,'center')
        ax=panel(fig,photo(1),x,14,83.5,82.4,(508,0,1238,720))
        pts=m[m[:,idx]>=8,:2]
        assert len(pts)==(107,135)[i]
        marker(ax,pts,cyan,1.65,'o',.31,.35,True)
    finish(fig,10)
def f13():
    fig=canvas(459,100.2)
    m=dat('13')
    m=m[m[:,1]==2]
    base=movie(360)
    end=movie(720)
    x,y=map(int,m[0,2:4])
    W,H=68,64
    left,top=x-32,y-31
    u,v=x-left,y-top
    shift=np.array([[1.,0.,-left],[0.,1.,-top],[0.,0.,1.]])
    transforms=json.loads((results/'E7/transforms.json').read_text())
    for i,step in enumerate((0,5,15,30,60)):
        start=i*92.6
        if not step:im=base[top:top+H,left:left+W]
        else:
            model=transforms[str(step)]
            M=np.array(model['to360'][model['ids'].index(720)])
            im,mask=inverse_warp(end,shift@M,(H,W))
            assert mask.all()
        note(fig,start+44.25,7.1,'360번 원본' if i==0 else f'{step}프레임 간격',8.6,.22,ink,'center')
        ax=panel(fig,im,start,15,88.6,84)
        if i:
            px,py=m[i-1,6:8]-[left,top]
            ax.plot([u,px],[v,py],color=white,lw=.88,path_effects=shade(1.85),zorder=3)
            marker(ax,(px,py),cyan,5.4,'o',1.12,.65)
        marker(ax,(u,v),gold,7.3,'+',1.47,.7)
    finish(fig,13)
def f11():
    sys.path.insert(0,str(exp))
    import E5
    summary=json.loads((root/'results/panorama/harris/summary.json').read_text())
    H=np.asarray(summary['pairs'][0]['H_to_next'],float)
    g=cv2.cvtColor(photo(0),cv2.COLOR_RGB2GRAY)
    with (results/'E5/table.csv').open(encoding='utf-8-sig') as fp:
        table={r['warp']:r for r in csv.DictReader(fp) if r['pair']=='0-1'}
    fig=canvas(478,89)
    x,y=396,798
    box=np.s_[y-86:y+86,x-134:x+134]
    for i,(name,img,inside,holes) in enumerate(E5.compare(g,H)):
        assert int(table[name]['holes'])==holes.sum()
        assert inside[box].all()
        label=('정방향 최근접','정방향 쌍선형 분배','역방향 최근접','역방향 쌍선형 보간')[i]
        pix=np.repeat(np.rint(img[box]).astype(np.uint8)[:,:,None],3,axis=2)
        pix[holes[box]]=[253,74,57]
        x0=i*120.5
        note(fig,x0+58,6.5,label,8.5,.22,ink,'center')
        ax=panel(fig,pix,x0,14,116.5,75,interpolation='nearest')
    finish(fig,11)

def f12():
    summary=json.loads((root/'results/panorama/harris/summary.json').read_text())
    H=np.asarray(summary['pairs'][2]['H_to_next'],float)
    _,mask=inverse_warp(photo(2),H,(720,1280))
    def mid(y):
        valid=np.flatnonzero(mask[y])
        return (valid[0]+valid[-1])/2
    fig=canvas(469,94)
    left,right,top,bot=273,543,150,389
    for i,key in enumerate([0,10,50,200,'full']):
        im=cv2.imread(str(results/'E6'/('2-3_'+str(key)+'.png')))[:,:,::-1]
        x0=i*94.8
        note(fig,x0+44.9,6.5,(str(key)+' px' if i!=4 else '전체 겹침'),8.6,.22,ink,'center')
        ax=panel(fig,im,x0,14,89.8,80,(left,top,right,bot))
        for y,m in [(top+12,'v'),(bot-12,'^')]:
            marker(ax,[mid(y),y],gold,4.7,m,.35,.57,True)
    finish(fig,12)

def f14():
    path=root/"results/panorama/harris/panorama_full.png"
    im=cv2.imread(str(path))
    if im is None or im.shape[1]!=4096:
        raise FileNotFoundError(path)
    sfile=figs/"figure_14.png"
    sfile.write_bytes(path.read_bytes())


def f15():
    with (results/"E9/landmarks.csv").open(encoding="utf-8-sig",newline="") as fp:
        points=list(csv.DictReader(fp))
    target=cv2.imread(str(root/"data/Set2_frames/frame_003.jpg"))[:,:,::-1]
    fig=canvas(166,93.375)
    ax=panel(fig,target,0,0,166,93.375)
    colors={"background":cyan,"roof":orange,"object":"#ff488b"}
    for row in points:
        obs=[float(row[k]) for k in ("x","y")]
        pred=[float(row[k]) for k in ("predicted_x","predicted_y")]
        co=colors[row["group"]]
        ax.annotate("",xy=pred,xytext=obs,arrowprops=dict(arrowstyle="->",lw=.72,color=co,
                    shrinkA=0,shrinkB=0,mutation_scale=5,path_effects=shade(1.2)))
        marker(ax,obs,co,2.7,'o',.72,.48)
    finish(fig,15)
    (figs/"figure_16.png").write_bytes((results/"E9/panorama.png").read_bytes())


def detail():
    # 그림 12 아래 행. 표시한 경계 근처의 작은 건물 윤곽을 다섯 조건에서 같은 위치로 읽는다.
    for i,label in enumerate(("0","10","50","200","full"),17):
        frame=cv2.imread(str(results/"E6"/("2-3_"+label+".png")))
        if not cv2.imwrite(str(figs/f"figure_{i:02d}.png"),frame[376:390,339:373]):
            raise OSError("그림 12 세부 영역 저장 실패")


if __name__=="__main__":
    for n in (list(map(int,sys.argv[1:])) or list(range(8,16))):
        globals()["f"+str(n)]()
        if n==12:
            detail()
