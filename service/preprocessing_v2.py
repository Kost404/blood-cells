"""Геометрия и цвет из BloodCells_v2.ipynb."""
import numpy as np
import cv2

SIDE = 168


def locate(x):
    h,w=x.shape[:2]
    t=cv2.resize(x,(192,144),interpolation=cv2.INTER_AREA).astype(np.float32)
    ref=np.maximum(np.percentile(t,94,axis=(0,1)).astype(np.float32),40)
    q=t*(220./ref)
    r,g,b=cv2.split(q)
    color=b-.72*g-.28*r
    excess=np.maximum(color-np.median(color)-12,0)
    density=cv2.GaussianBlur(excess,(0,0),8)
    _,peak,_,(px,py)=cv2.minMaxLoc(density)
    if max(h,w)/min(h,w)<1.15:
        side=min(h,w)
        return (w-side)//2,(h-side)//2,side,float(peak)
    if peak<4:
        dark=np.maximum(170.-q.mean(2),0)
        _,_,_,(px,py)=cv2.minMaxLoc(cv2.GaussianBlur(dark,(0,0),7))
    side=max(1,round(.60*min(h,w)))
    l=int(np.clip(round((px+.5)*w/192-side/2),0,w-side))
    t=int(np.clip(round((py+.5)*h/144-side/2),0,h-side))
    return l,t,side,float(peak)


def prepare(x,view='norm'):
    l,t,s,_=locate(x)
    a=cv2.resize(x[t:t+s,l:l+s],(SIDE,SIDE),interpolation=cv2.INTER_AREA)
    if view=='raw':
        return a
    lo,hi=np.percentile(a,[2,97],axis=(0,1)).astype(np.float32)
    bottom=np.array([78,52,116],np.float32)
    top=np.array([239,226,232],np.float32)
    gain=(top-bottom)/np.maximum(hi-lo,24)
    return np.uint8(np.clip((a.astype(np.float32)-lo)*gain+bottom+.5,0,255))


def clip(x):
    return np.uint8(np.clip(x,0,255))


def pack(x):
    norm=prepare(x)
    h,w=x.shape[:2]
    if max(h,w)/min(h,w)<1.15:
        return np.dstack([norm,np.zeros_like(norm),np.zeros((SIDE,SIDE),np.uint8)])
    thumb=cv2.resize(x,(192,144),interpolation=cv2.INTER_AREA)
    lo,hi=np.percentile(thumb,[10,90],axis=(0,1)).astype(np.float32)
    raw=prepare(x,'raw').astype(np.float32)
    # В опорном диапазоне 10…90% фона значения каждого канала становятся 128…200.
    frame=clip((raw-hi)*(72./np.maximum(hi-lo,12.))+200.)
    return np.dstack([norm,frame,np.ones((SIDE,SIDE),np.uint8)])
