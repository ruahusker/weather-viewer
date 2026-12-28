import json, hashlib, math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from pyproj import Transformer
from PIL import Image, ImageDraw, ImageFont

def utc(t):
    return datetime.fromtimestamp(int(t), timezone.utc).strftime('%Y-%m-%d %HZ')

def load(case):
    r=json.loads((case/'receipt.json').read_text())
    with (case/'weather.npz').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=r['packet']:
            raise ValueError('packet digest mismatch')
        f.seek(0)
        with np.load(f,allow_pickle=False) as z:
            d=dict(z)
    t=int(d['epoch'])
    if utc(t)!=datetime.strptime(str(r['stamp']),'%Y%m%d%H').strftime('%Y-%m-%d %HZ') or max(d['minutes'])>0:
        raise ValueError('issue clock mismatch')
    def clocks(a):
        if isinstance(a,(list,tuple)):
            for b in a:
                clocks(b)
        elif isinstance(a,(int,float)) and a>t:
            raise ValueError('scan after issue')
    for s in r['raw_scans'].values():
        clocks(s.get('abi'))
        for pair in (s.get('radar') or {}).values():
            clocks(pair)
    d['upper'][d['upper_t']>t-7200]=np.nan
    return d

def clip(x):
    return np.clip(x,0,1)

def smooth(x,r):
    return nd.gaussian_filter(x,r,mode='nearest')

def resize(a,size):
    return np.array(Image.fromarray(a).resize(size,Image.Resampling.BILINEAR))

def blocks(a,n,maximum=False):
    h,w=a.shape
    b=np.pad(a,((0,-h%n),(0,-w%n)),mode='edge')
    b=b.reshape(b.shape[0]//n,n,-1,n)
    return b.max((1,3)) if maximum else b.mean((1,3))

def sample(a,x,y):
    return nd.map_coordinates(a,(y,x),order=1,mode='nearest')

class Analysis:
    def __init__(self,d):
        self.d=d
        self.t=int(d['epoch'])
        self.shape=d['active'].shape
        self.z=np.nan_to_num(d['elev'])
        self.h=blocks(self.z,6)
        self.y,self.x=np.indices(self.h.shape,dtype='f')
        proj=Transformer.from_crs(4326,5070,always_xy=True)
        lon,lat=proj.transform(18000*self.x-2811000,3327000-18000*self.y,direction='INVERSE')
        self.lon=lon.astype('f')
        self.lat=lat.astype('f')
        angle=np.deg2rad(.6029*(self.lon+96))
        self.c,self.s=np.cos(angle),np.sin(angle)
        def locate(s):
            x,y=proj.transform(*s[:,:2].T)
            return np.stack(((x+2811000)/18000,(3327000-y)/18000),1)
        self.xy=locate(d['sites'])
        self.uxy=locate(d['upper_sites'])
        points=np.stack((self.x,self.y),-1)
        def analyze(values,default=0,upper=False):
            xy=self.uxy if upper else self.xy
            valid=np.isfinite(values)&np.isfinite(xy).all(1)
            if not valid.any():
                return np.zeros_like(self.h)+default
            dist,idx=cKDTree(xy[valid]).query(points,k=list(range(1,min(valid.sum(),10)+1)))
            w=(dist**2+(25 if upper else 2))**-1.25
            return ((values[valid][idx]*w).sum(2)/w.sum(2)).astype('f')
        a=d['asos']
        z=d['sites'][:,2]
        def latest(b):
            return np.where(np.isfinite(b[-1]),b[-1],np.where(np.isfinite(b[-2]),b[-2],b[-3]))
        temp=(a[:,:,0]-32)/1.8
        dew=(a[:,:,1]-32)/1.8
        self.temp=analyze(latest(temp)+.006*z,15)
        self.dew=analyze(latest(dew)+.002*z,5)
        self.u=analyze(latest(a[:,:,2])*.44704)
        self.v=analyze(latest(a[:,:,3])*.44704)
        self.gust=analyze(latest(a[:,:,5])*.44704)
        p=np.where(np.abs(a[:,:,6])<65,a[:,:,6],a[:,:,7])
        self.p=1000+analyze(latest(p),13)
        self.dp=analyze(np.clip(p[-1]-p[-4],-8,8))
        self.dt=analyze(np.clip(temp[-1]-temp[-4],-12,12))
        self.sky=analyze(latest(a[:,:,9])/100,.5)
        # Regress 24 hours against local solar heating with a linear trend removed.
        hrs=np.arange(-24,1,dtype='f')[:,None]
        phase=self.wave(hrs,d['sites'][:,0])
        good=np.isfinite(temp)
        n=good.sum(0).clip(1)
        def center(v):
            return np.where(good,v-np.where(good,v,0).sum(0)/n,0)
        b=center(hrs)
        w=center(phase)
        w-=b*(b*w).sum(0)/(b*b).sum(0).clip(1)
        amp=(w*center(temp)).sum(0)/((w*w).sum(0)+.6)
        self.amp=analyze(np.where(n>11,amp.clip(1,14),np.nan),5)
        upper=d['upper']
        def level(i,j,default):
            a=upper[:, :, i,j]
            return analyze(np.where(np.isfinite(a[-1]),a[-1],a[0]),default,True)
        self.u7,self.v7,self.u5,self.v5=[level(i,j,k)*.51444 for i,j,k in [(2,2,16),(2,3,0),(3,2,25),(3,3,0)]]
        self.t7=level(2,0,-3)
        self.t5=level(3,0,-18)
        self.rh=clip(1-(self.t7-level(2,1,-12))/18)
        self.t8=level(1,0,6)
        self.ir,self.wv=[self.satellite(a.astype('f'),fallback) for a,fallback in zip(d['abi'][-1],(self.temp-.006*self.h-8,-30))]
        self.radar=blocks(np.nan_to_num(d['base'][-1].astype('f'),nan=-32),6,True)
        self.tracks=tracks(d)
        # Independent rain evidence for areas with no radar coverage.
        wet=(a[-1,:,12]>0)|(a[-1,:,8]>.005)
        wet &= np.isfinite(self.xy).all(1)
        self.wet=np.zeros_like(self.h)
        if wet.any():
            dist=cKDTree(self.xy[wet]).query(points)[0]
            self.wet=np.exp(-.32*dist**2).astype('f')
    def satellite(self,a,default):
        count=blocks(np.isfinite(a).astype('f'),6)
        return np.where(count>.1,blocks(np.nan_to_num(a),6)/count.clip(.1),default)
    def wave(self,h,lon=None):
        phase=(self.t/3600%24+h+(self.lon if lon is None else lon)/15-15)*np.pi/12
        return np.cos(phase)+.16*np.cos(2*phase+.5)
    def gridwind(self,u,v):
        return self.c*u-self.s*v,-self.s*u-self.c*v
    def full(self,a):
        return resize(a,(self.h.shape[1]*6,self.h.shape[0]*6))[:self.shape[0],:self.shape[1]]

def tracks(d):
    # Match storm neighborhoods one hour apart on 9 km blocks.
    def field(a):
        a=a.astype('f')
        return blocks(np.nan_to_num(a,nan=-32),3,True),blocks(np.isfinite(a).astype('f'),3)
    new,valid=field(d['base'][-1])
    old,prev=field(d['base'][2])
    score=smooth(clip((new-19)/25)**2,4)
    y,x=np.where((score==nd.maximum_filter(score,17))&(score>.014))
    out=[]
    for j,i in sorted(zip(y,x),key=lambda p:-score[p])[:70]:
        if min(j,i,new.shape[0]-j,new.shape[1]-i)<21:
            continue
        sl=np.s_[j-10:j+11,i-10:i+11]
        a=clip((new[sl]-16)/30)
        def patches(arr):
            return np.lib.stride_tricks.sliding_window_view(arr[j-20:j+21,i-20:i+21],(21,21))
        b=clip((patches(old)-16)/30)
        weight=patches(prev)*valid[sl]
        total=((a*a+b*b)*weight).sum((2,3))
        r=2*(a*b*weight).sum((2,3))/(total+3)
        dy,dx=np.unravel_index(r.argmax(),r.shape)
        out.append((3*i+1,3*j+1,3*(10-dx),3*(10-dy),r.max(),new[sl].max(),(new[sl]>=35).sum(),(old[sl]>=35).sum()))
    return out

RAD=([-32,5,10,15,20,25,30,35,40,45,50,55,60,70],
     '101c2d 253d54 446784 5babc4 39c993 219953 127537 f4dc51 f9a636 f36437 d62f45 e461bf f7deff ffffff')
THERM=([-40,-25,-15,-5,0,5,10,15,20,25,30,35,40,50],
       'eeeaff b194dc 7656ba 4179ca 73d5ff 31999e 6eb675 ccd873 ffdd76 f39846 e05436 c92b59 982c75 ff98bf')
DEW=([-30,-10,0,5,10,15,20,25,30],'684058 af735d e5b982 e1dcad 97c68d 50ad87 007768 2456a6 af8cf0')
WIND=([0,3,6,9,12,16,22,32],'19233d 316394 30acaa 92d688 f6d259 f28c42 e44353 d498ec')
PRESS=([960,980,995,1005,1015,1025,1035,1050],'982963 bf4663 ec9266 f1cd96 d2e2d9 71aecb 416298 46356f')
WATER=([0,.2,1,3,6,12,25,50,100,200,400,800],'101c2d 26455b 3c91b2 27b4a4 38b768 add655 ffe665 ffa33c e84c51 b350b4 a6a3fb ffffff')
IR=([-80,-60,-45,-30,-10,10,35],'ff80ab ffbd50 fdfbda b4cbe1 6884a6 27425e 101c2d')
WV=([-65,-50,-40,-30,-20,-10,0],'edc9fb 92cbff 4889b4 3e5064 885543 dca059 f6edb4')

def color(a,pal):
    levels,colors=pal
    rgb=np.array([list(bytes.fromhex(c)) for c in colors.split()])
    values=np.linspace(levels[0],levels[-1],1024)
    lut=np.stack([np.interp(values,levels,row) for row in rgb.T],1).astype('uint8')
    return lut[(clip((np.nan_to_num(a,nan=levels[0])-levels[0])/(levels[-1]-levels[0]))*1023).astype(int)]

def label(g,xy,s,size=15,fill='white',stroke=0):
    g.text(xy,s,fill=fill,font=ImageFont.load_default(size=size),stroke_width=stroke,stroke_fill='#0b1622')

def panel(d,w,title,a,pal,wind=None,contour=None,grid=False,rain=None):
    h=round(w*1077/1805)
    canvas=Image.new('RGB',(w,h+59),'#0b1622')
    g=ImageDraw.Draw(canvas)
    label(g,(9,4),title,17)
    def scale(v):
        return resize(np.nan_to_num(v.astype('f')),(w,h))
    vals=scale(a)
    rgb=color(vals,pal)
    if rain is not None:
        b=scale(rain)
        coverage=scale(blocks(np.isfinite(d['base'][-1]).astype('f'),6))
        rgb[coverage<.05]=(rgb[coverage<.05]*.62+[30,5,20]).astype('uint8')
        rgb[b>=19]=color(b,RAD)[b>=19]
    if contour is not None:
        p=np.floor(scale(contour)/4)
        rgb[(np.diff(p,axis=0,prepend=p[:1])!=0)|(np.diff(p,axis=1,prepend=p[:,:1])!=0)]=[30,40,60]
    rgb[scale(d['active'])<.5]=[6,14,26]
    canvas.paste(Image.fromarray(rgb),(0,27))
    f=w/1805
    if 'states' in d:
        line=[]
        for x,y in d['states']:
            if np.isfinite(x+y):
                line.append((float(x*f),float(y*f+27)))
            else:
                if len(line)>1:
                    g.line(line,fill='#84939e')
                line=[]
        if len(line)>1:
            g.line(line,fill='#84939e')
    if wind is not None:
        u,v=map(scale,wind)
        for j in range(16,h,31):
            for i in range(16,w,31):
                r=math.hypot(u[j,i],v[j,i])
                if r<.8 or not d['active'][int(j/f),int(i/f)]:
                    continue
                dx,dy=np.array([u[j,i],v[j,i]])*min(19/r,1.9)
                x,y=i+dx,j+27+dy
                g.line((i,j+27,x,y),'#101827',2)
                g.ellipse((x-2,y-2,x+2,y+2),'white')
    if grid:
        for i in range(0,1800,200):
            for j in range(0,1080,200):
                x,y=i*f,j*f+27
                g.line((x-4,y,x+4,y),'white')
                g.line((x,y-4,x,y+4),'white')
                if i==0 or j==0:
                    label(g,(x+3,y+1),str(i+j),13,stroke=1)
    for i,(value,c) in enumerate(zip(pal[0],pal[1].split())):
        x=i*w//len(pal[0])
        g.rectangle((x,28+h,x+w//len(pal[0]),34+h),'#'+c)
        label(g,(x+3,h+36),str(value),13)
    return canvas

def brief(case:Path,dest:Path)->None:
    d=load(case)
    a=Analysis(d)
    dest.mkdir(exist_ok=True,parents=True)
    im=Image.new('RGB',(1800,1250),'#060e1a')
    label(ImageDraw.Draw(im),(14,7),'OBSERVATIONS    /    '+utc(a.t)+'     + grid every 200 cells    |    white dots are vector heads',21)
    for i,args in enumerate([
        ('IR C13  °C   +   base echoes >=20 dBZ (green 20, yellow 35, red 45, pink 55)',a.ir,IR,None,None,True,blocks(a.radar,1,True)),
        ('Dewpoint °C   /   10 m wind   /   MSLP every 4 hPa',a.dew-.002*a.h,DEW,a.gridwind(a.u,a.v),smooth(a.p,2),True),
        ('C09 °C   /   latest available 500 hPa winds',a.wv,WV,a.gridwind(a.u5,a.v5),None,True),
        ('2 m temperature °C   /   latest available 700 hPa winds',a.temp-.006*a.h,THERM,a.gridwind(a.u7,a.v7),None,True)]):
        im.paste(panel(d,896,*args),(i%2*900,42+i//2*603))
    im.save(dest/'weather.png')
    lines=[f'Issue {utc(a.t)}. Balloon cycles '+', '.join(utc(t) for t in d['upper_t'] if t<=a.t-7200),
           'x right y down from upper left, 3 km/cell. Screen vectors in cells/hour. IR radar overlay uses 18 km maxima. Muted purple tint where radar unavailable. Missing IR filled with surface proxy, WV with -30. Surface and balloon fields distance weighted, sparse near edges.',
           'offset min / % valid base, C13, C09 / counts >=20, >=35, >=45 dBZ']
    for m,b,c in zip(d['minutes'],d['base'],d['abi']):
        lines.append(f'{m} '+ ' '.join(f'{100*np.isfinite(v).mean():.1f}' for v in (b,*c))+' '+' '.join(str((b>=k).sum()) for k in (20,35,45)))
    lines.append('Echo centers x y / 1h pattern dx dy similarity (low <.35 unreliable; search +/-30) / max dBZ, #9km boxes >=35 now, -1h in fixed 189 km square / C13 min now, -1h C')
    for x,y,dx,dy,r,m,n,b in a.tracks[:38]:
        ir=d['abi'][[4,2],0,y-30:y+31,x-30:x+31]
        lines.append(f'{x} {y}  {dx} {dy} {r:.2f}  {m:.0f} {n} {b}  '+' '.join(str(v.min()) if v.size else '?' for v in [v[np.isfinite(v)] for v in ir]))
    lines.append('Regional samples: x y | z m T Td C p hPa 3h dT dp | 10m dx dy convergence (10^-5/s) | 700 dx dy T Td-depression | 500 dx dy T | C13 C09. Upper data older, gaps use prior cycle.')
    u,v=a.gridwind(a.u,a.v)
    conv=-(np.gradient(smooth(u,2),axis=1)+np.gradient(smooth(v,2),axis=0))/.18
    fields=[a.h,a.temp-.006*a.h,a.dew-.002*a.h,a.p,a.dt,a.dp,u*1.2,v*1.2,conv,*[k*1.2 for k in a.gridwind(a.u7,a.v7)],a.t7,18*(1-a.rh),*[k*1.2 for k in a.gridwind(a.u5,a.v5)],a.t5,a.ir,a.wv]
    for y in range(60,1077,90):
        for x in range(60,1805,96):
            if d['active'][y,x]:
                lines.append(f'{x} {y} '+' '.join(f'{k[y//6,x//6]:.0f}' for k in fields))
    # Retain full geographic extent even if a different case has longer rows.
    split=next(i+1 for i,v in enumerate(lines) if v.startswith('Regional samples'))
    content='\n'.join(lines)
    if len(content.encode())>18000:
        content='\n'.join(lines[:split]+lines[split::2])
    assert len(content.encode())<=18000
    (dest/'brief.txt').write_text(content,encoding='utf8')

def validate(decision):
    if decision is None:
        return []
    if type(decision)!=dict or set(decision)!={'zones'} or type(decision['zones'])!=list or len(decision['zones'])>10:
        raise ValueError('expected object with zones list of length 0..10')
    properties=json.loads(Path(__file__).with_name('schema.json').read_text())['properties']['zones']['items']['properties']
    for i,z in enumerate(decision['zones']):
        if type(z)!=dict or set(z)!=set(properties):
            raise ValueError(f'zone {i}: wrong fields')
        for k,r in properties.items():
            if k=='kind':
                ok=z[k] in r['enum'] and type(z[k])==str
            else:
                ok=type(z[k])==int and r['minimum']<=z[k]<=r['maximum']
            if not ok:
                raise ValueError(f'zone {i}: invalid {k}')
        if z['end']<=z['start']:
            raise ValueError(f'zone {i}: end must follow start')
    return [z.copy() for z in decision['zones']]

def controls(a,zones,h,vx,vy):
    weight={k:np.zeros_like(a.h) for k in ('convection','shield','suppress')}
    best=np.zeros_like(a.h)
    mx,my=vx,vy
    for z in zones:
        age=h-z['start']
        ramp=min(1,(age+1)/2,(z['end']-h+1)/2)
        if ramp<=0:
            continue
        x=(6*a.x+2.5-z['x']-age*z['dx'])/z['rx']
        y=(6*a.y+2.5-z['y']-age*z['dy'])/z['ry']
        w=clip(1-x*x-y*y)*ramp*z['strength']/3
        kind=z['kind']
        np.maximum(weight[kind],w,out=weight[kind])
        if kind!='suppress':
            mx=np.where(w>best,z['dx']/6,mx)
            my=np.where(w>best,z['dy']/6,my)
            best=np.maximum(w,best)
    suppress=weight['suppress']
    steer=.72*best*(1-suppress)
    return (weight['convection'],weight['shield'],suppress,
            vx+steer*(mx-vx),vy+steer*(my-vy))

def motion(a,vx,vy):
    total=np.zeros_like(a.h)
    sx,sy=total.copy(),total.copy()
    for x,y,dx,dy,r,m,n,b in a.tracks:
        if r<.32:
            continue
        w=np.exp(-((6*a.x-x)**2+(6*a.y-y)**2)/3500)*r**3*min(1,n/25)
        total+=w
        sx+=w*dx/6
        sy+=w*dy/6
    return (sx+.035*vx)/(total+.035),(sy+.035*vy)/(total+.035),total/(total+.10)

def pressurewind(p):
    py,px=np.gradient(smooth(p,3))
    # 18 km gradient, midlatitude f, friction and cross-isobar inflow
    speed=np.hypot(px,py)
    factor=26/np.sqrt(1+(speed/.64)**2)
    return factor*(py-.36*px),factor*(-px-.36*py)

def magnitude_gradient(x):
    return np.hypot(*np.gradient(smooth(x,1.3)))

def theta_e(t,td,p):
    # Equivalent potential temperature in K, with approximate LCL temperature.
    e=6.112*np.exp(17.67*td/(243.5+td))
    mixing=.622*e/(p-e)
    tk=t+273.15
    return tk*(1000/p)**.286*np.exp(2650*mixing/(tk-1.23*(t-td)))

def integrate(a,zones):
    X,Y=a.x,a.y
    z=a.h
    zero=np.zeros_like(z)
    p0=smooth(a.p,1.5)
    p=p0
    px0,py0=pressurewind(p0)
    wx0,wy0=a.gridwind(a.u,a.v)
    wx,wy=wx0,wy0
    x7,y7=a.gridwind(a.u7,a.v7)
    x5,y5=a.gridwind(a.u5,a.v5)
    vx0=(.56*x7+.44*x5)*.2
    vy0=(.56*y7+.44*y5)*.2
    obsx,obsy,confidence=motion(a,vx0,vy0)
    # Broad cloud moisture separate from short-lived deep echo memory.
    cloud=clip((a.temp-.006*z-a.ir-6)/36)
    humid=.43*a.rh+.35*cloud+.22*clip((-a.wv-22)/24)
    q=a.dew
    amp=.78*a.amp+.22*(4+clip((a.temp-q-4)/20)*5)
    mean0=a.temp-amp*a.wave(0)
    mean=mean0
    t=a.temp
    t5,t7,t8=a.t5,a.t7,a.t8
    memory=smooth(clip((a.radar-18)/30),1.35)
    # Overlap and consistency distinguish organized moving outflow from stationary fronts.
    organized=clip(memory*1.8)*confidence
    wake=smooth(organized,2)
    pool=zero
    spent=zero
    activity=zero
    original=a.d['base'][-1].astype('f')
    # Analyze gaps from very cold opaque cloud or nearby wet reports only.
    cold=clip((-a.ir-46)/19)*clip((-a.wv-31)/15)
    proxy=a.full(np.maximum(35*a.wet,32*cold))
    proxy[proxy<14]=-32
    original=np.where(np.isfinite(original),original,proxy)
    memory=np.maximum(memory,smooth(clip((blocks(original,6,True)-18)/30),1.35))
    # Track accumulated displacements instead of repeatedly smoothing the 3 km observation.
    sx=sy=zero
    dp=smooth(a.dp,4)
    terrain_y,terrain_x=np.gradient(smooth(z,1.6))
    vort=(np.gradient(smooth(x5,4),axis=0)-np.gradient(smooth(y5,4),axis=1))
    wave_lift=clip((vort-sample(vort,X+vx0*4,Y+vy0*4))/.8)
    boundary=clip(-(np.gradient(smooth(wx,2),axis=1)+np.gradient(smooth(wy,2),axis=0))/.85)
    for h in range(85):
        if h:
            wave=a.wave(h)
            day=clip((wave+.65)/1.6)
            def move(field,x,y):
                return sample(field,X-x,Y-y)
            # Phase speed limited relative to cloud-layer mean. Retain some stationary pressure.
            cx=.59*vx0+.035*wx
            cy=.59*vy0+.035*wy
            pred=move(p,cx,cy)
            tendency=dp/3-(move(p0,cx,cy)-p0)
            p=pred+.48*np.clip(tendency,-1,1)*math.exp(-(h-1)/4)+.006*(p0-pred)+.003*(1014-pred)
            p=p.clip(930,1060)
            gx,gy=pressurewind(p)
            keep=math.exp(-h/12)
            mix=.85+.23*day
            # Modest mixing of lower free-atmosphere momentum in the boundary layer.
            coupling=(1-keep)*(.12+.13*day)
            wx=mix*((1-coupling)*gx+coupling*.52*x7+keep*(wx0-px0))
            wy=mix*((1-coupling)*gy+coupling*.52*y7+keep*(wy0-py0))
            # Relax advected surface properties toward local daily background.
            lx=.16*wx+.028*x7
            ly=.16*wy+.028*y7
            mean=.976*move(mean,.78*lx,.78*ly)+.024*mean0
            q=.982*move(q,lx,ly)+.018*a.dew
            t5=.986*move(t5,.12*x5,.12*y5)+.014*a.t5
            t7=.985*move(t7,.13*x7,.13*y7)+.015*a.t7
            t8=.98*move(t8,lx,ly)+.02*a.t8
            humid=move(humid,.8*vx0,.8*vy0)
            pool=.79*move(pool,.6*lx,.6*ly)
            t=mean+amp*wave*(1-.32*(humid-.45))-pool
            q=np.minimum(q,t-.004*z+1)
            spread=np.maximum(0,t-q-.004*z)
            # Instability proxy based on lifted surface parcel cooling to 500 hPa.
            parcel=np.maximum(t,mean+.35*amp)-.006*z
            theta=theta_e(parcel,np.minimum(parcel,q-.002*z),p*np.exp(-z/8400))
            delta=theta-theta_e(t5,t5,np.full_like(t5,500))
            buoy=clip((delta+5)/18)*clip((q-.002*z+2)/12)
            cap=clip((t7+22-parcel-.006*z)/7)
            buoy*=1-.48*cap
            conv=clip(-(np.gradient(smooth(wx,1.4),axis=1)+np.gradient(smooth(wy,1.4),axis=0))/.95)
            wave_lift=.993*move(wave_lift,cx,cy)
            drift=smooth(organized,1.5)
            bx=cx+drift*(obsx-cx)
            by=cy+drift*(obsy-cy)
            boundary=.98*move(boundary,bx,by)
            organized=.88*move(organized,obsx,obsy)
            # Avoid treating an outflow wind shift as fixed synoptic convergence.
            conv*=1-.93*wake*math.exp(-(h-1)/12)
            front=clip((magnitude_gradient(mean+.52*q)-.20)/.90)
            conv=clip(conv+.55*boundary+.28*wave_lift)
            slope=clip((wx*terrain_x+wy*terrain_y)/950)
            saturation=clip(1-spread/12)
            ascent=clip(.55*conv+.28*front+.45*slope+.18*clip((1011-p)/14))
            humid=clip(.957*humid+.043*(.42*a.rh+.42*saturation+.48*ascent)+.019*memory)
            # Cloud-layer steering, with gradual loss of observed propagation signal.
            follow=math.exp(-h/5)
            vx=vx0+follow*(obsx-vx0)+.035*(wx-wx0)*(1-follow)
            vy=vy0+follow*(obsy-vy0)+.035*(wy-wy0)*(1-follow)
            boost,shield,cut,vx,vy=controls(a,zones,h,vx,vy)
            if h<=10:
                sx=move(sx,vx,vy)+vx
                sy=move(sy,vx,vy)+vy
            incoming=clip(np.minimum.reduce([X,Y,X.max()-X,Y.max()-Y])/4)
            memory=move(memory,vx,vy)*incoming
            moist=clip(.65*humid+.35*saturation+.16)
            # Initiation along convergence maxima plus organized regeneration.
            support=buoy*(.77+.23*day)
            forcing=.9*conv+.37*front+.18*slope
            focus=forcing-smooth(forcing,2.5)
            # Normalize convergence for gradual loss of the initial surface analysis.
            trigger=(.45*organized+(1+.12*(1-keep))*forcing+.48*focus+.16*humid+.55*memory
                     +.37*boost-.85*cut-.10*pool-.18*spent-.40*clip((spent-.72)/.28))
            deep=clip((trigger-.445-.77*math.exp(-h/17))*3.8)*clip(.08+1.40*support)*clip(moist+.22)
            lift=.48*humid+.22*saturation+.42*ascent+.13*memory+.29*shield+.08*wave_lift-.5*cut
            strat=clip((lift-.74+.085*clip((2-t7)/9)*clip((humid-.45)/.30))*3.8)*clip((humid+saturation-.58)*1.2)
            source=np.maximum((36+8*clip(.40+focus*3))*deep,(17+5*buoy)*strat)
            adv=move(activity,vx,vy)*incoming
            decay=clip(.47+.22*moist+.14*support+.11*boost+.08*shield-.5*cut)
            activity=np.maximum(adv*decay,source*.78+np.minimum(adv,source)*.22)
            memory=clip(.77*memory+.24*clip((activity-10)/25)-.3*cut)
            # A local refractory time after intense overturning discourages fixed cores.
            spent=clip(.86*spent+.38*clip((activity-17)/18))
            pool=clip(pool/6+.23*clip((activity-12)/19)*clip((spread+5)/9))*6
        else:
            vx,vy=obsx,obsy
        # Blend early observed structure with regenerating precipitation.
        refl=a.full(activity)+10
        if not h:
            refl=original.copy()
        elif h<=10:
            ix=a.full(sx)*(-6)+np.arange(a.shape[1],dtype='f')
            iy=a.full(sy)*(-6)+np.arange(a.shape[0],dtype='f')[:,None]
            echo=nd.map_coordinates(original,(iy,ix),order=1,mode='constant',cval=-32)
            loss=h*(4.9-2.7*clip(memory+humid*.4+boost*.5)+3*cut)
            refl=np.maximum(refl,echo-a.full(loss))
        if h:
            refl[refl<12]=-32
        u=wx*a.c-wy*a.s
        v=-wx*a.s-wy*a.c
        yield h,refl,t,q,u,v,p,t8,t7,vx,vy

def sweep(prev,rate,vx,vy):
    # Integrate each endpoint over its half hour, depositing on the moving path.
    rain=np.zeros_like(prev)
    for source,sign in ((prev,1),(rate,-1)):
        j,i=np.nonzero(source)
        x,y=i.astype('f'),j.astype('f')
        dx=sign*6*sample(vx,(x-2.5)/6,(y-2.5)/6)
        dy=sign*6*sample(vy,(x-2.5)/6,(y-2.5)/6)
        amount=source[j,i]/6
        for m in range(3):
            f=(m+.5)/6
            xx,yy=x+dx*f,y+dy*f
            ix,iy=np.floor(xx).astype(int),np.floor(yy).astype(int)
            fx,fy=xx-ix,yy-iy
            for xx,w in [(ix,1-fx),(ix+1,fx)]:
                for yy,v in [(iy,1-fy),(iy+1,fy)]:
                    ok=(xx>=0)&(yy>=0)&(xx<rain.shape[1])&(yy<rain.shape[0])
                    np.add.at(rain,(yy[ok],xx[ok]),(amount*w*v)[ok])
    return rain

def generate(case:Path,decision:dict|None):
    zones=validate(decision)
    a=Analysis(load(case))
    mask=~a.d['active']
    qpf=np.zeros(a.shape,'f')
    snow=qpf.copy()
    kuch=qpf.copy()
    prev=qpf.copy()
    for hour,refl,t,q,u,v,p,t8,t7,vx,vy in integrate(a,zones):
        temp=a.full(t)-.006*a.z
        dew=np.minimum(temp,a.full(q)-.002*a.z)
        U,V=a.full(u),a.full(v)
        speed=np.hypot(U,V)
        gust=np.maximum(speed*1.42+clip((refl-30)/20)*11,a.full(a.gust)*math.exp(-hour/3))
        # Wet-bulb surrogate and warm nose at levels above local terrain.
        wet=temp-.32*(temp-dew)
        warm=np.maximum(np.where(a.h<1350,t8,-50),np.where(a.h<2900,t7,-50))
        frac=clip((1.65-wet)/2)*a.full(clip((3.5-warm)/3))
        low=refl.copy()
        wet_echo=refl>=12
        low[wet_echo]-=np.minimum(7,(temp[wet_echo]-dew[wet_echo])*.32)
        # Z-R conversion with a ceiling for hail-contaminated returns.
        rate=np.zeros_like(qpf)
        valid=low>=14
        db=low[valid]
        rate[valid]=np.minimum(85,10**((db-23.01)/16))
        # Generated cores occupy only a fraction of the coarse grid volume.
        rate[valid]*=1-.62*min(1,hour/3)*clip((db-31)/15)
        rain=sweep(prev,rate,vx,vy) if hour else np.zeros_like(rate)
        prev=rate
        qpf=qpf+rain
        frozen=rain*frac
        snow=snow+10*frozen
        peak=np.maximum(temp,a.full(warm))
        ratio=np.clip(12+( -2.15-peak)*np.where(peak> -2.15,np.float32(2),np.float32(1)),4,30)
        kuch=kuch+ratio*frozen
        grids=dict(refl=refl,refl1=low,temp=temp,dew=dew,u=U,v=V,gust=gust,mslp=a.full(p),
                   rain=rain,qpf=qpf.copy(),snow10=snow.copy(),kuchera=kuch.copy(),snowfrac=frac)
        for value in grids.values():
            value[mask]=np.nan
        yield hour,grids

def draw(case:Path,hour:int,grids:dict,path:Path)->None:
    d=load(case)
    t=int(d['epoch'])
    im=Image.new('RGB',(1800,2460),'#060e1a')
    label(ImageDraw.Draw(im),(15,9),f'ASTRA   /   EXPERIMENTAL     F{hour:02}      VALID  {utc(t+hour*3600)}      |      issued {utc(t)}     /     wind dots mark direction of travel',23)
    # Rotate true winds into the projection on a coarse geographic mesh.
    y,x=np.indices((108,181))
    lon,_=Transformer.from_crs(5070,4326,always_xy=True).transform(-2820000+x*30000,3336000-y*30000)
    angle=resize(np.deg2rad(.6029*(lon+96)).astype('f'),(1805,1077))
    u,v=grids['u'],grids['v']
    wind=u*np.cos(angle)-v*np.sin(angle),-u*np.sin(angle)-v*np.cos(angle)
    for i,(title,k,pal) in enumerate([
        ('Composite reflectivity   /   dBZ','refl',RAD),('2 m temperature   /   °C','temp',THERM),
        ('2 m dewpoint   /   °C','dew',DEW),('10 m wind   /   m/s','speed',WIND),
        ('Sea-level pressure   /   hPa   /   4 hPa contours','mslp',PRESS),('Total liquid   /   mm','qpf',WATER),
        ('Snow depth added   /   10 to 1   /   mm','snow10',WATER),('Snow depth added   /   Kuchera   /   mm','kuchera',WATER)]):
        a=np.hypot(u,v) if k=='speed' else grids[k]
        if k=='mslp':
            a=np.nan_to_num(a,nan=1013)
        im.paste(panel(d,896,title,a,pal,wind if k=='speed' else None,a if k=='mslp' else None),(i%2*900,48+i//2*603))
    im.save(path)
