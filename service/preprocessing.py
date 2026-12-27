"""Создано в BloodCells.ipynb. Изменяйте подготовку входа в ноутбуке."""
import cv2
import numpy as np

SIDE = 160


def locate(x):
    h,w = x.shape[:2]
    thumb = cv2.resize(x,(192,144),interpolation=cv2.INTER_AREA).astype(np.float32)
    score = np.maximum(thumb[:,:,2] - thumb[:,:,1] - 27., 0.)
    density = cv2.GaussianBlur(score,(0,0),9)
    _,peak,_,(px,py) = cv2.minMaxLoc(density)
    side = min(w,h,round(.58*h))
    left = int(np.clip(round((px+.5)*w/192-side/2),0,w-side))
    top = int(np.clip(round((py+.5)*h/144-side/2),0,h-side))
    return left, top, side, float(peak)


def prepare(x, view='roi'):
    if view=='frame':
        h,w = x.shape[:2]
        a = abs(h-w)//2
        x = cv2.copyMakeBorder(x,a if w>h else 0,w-h-a if w>h else 0,
                               a if h>w else 0,h-w-a if h>w else 0,cv2.BORDER_REPLICATE)
    else:
        l,t,s,_ = locate(x)
        x = x[t:t+s,l:l+s]
    return cv2.resize(x,(SIDE,SIDE),interpolation=cv2.INTER_AREA)
