"""Conservative image-based shaft and clubhead detections in original frame pixels."""
import cv2
import numpy as np


def detect(frame, wrist, unit, detector):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lines = detector.detect(gray)[0]
    if lines is None:
        return None
    best, score = None, 0
    for line in lines[:,0]:
        a,b = line.reshape(2,2)
        if np.linalg.norm(a-b) < .42*unit:
            continue
        if np.linalg.norm(a-wrist) > np.linalg.norm(b-wrist):
            a,b = b,a
        u = (b-a)/np.linalg.norm(b-a)
        n = np.array([-u[1],u[0]])
        if abs((a-wrist)@n) > .32*unit or (a-wrist)@u > .95*unit:
            continue
        far = (b-wrist)@u/unit
        if not .88 < far < 2.45:
            continue
        # Rectify a narrow strip along this shaft edge, at 100 px per torso.
        grid = (b + unit*.01*(np.arange(-65,125)[:,None,None]*u +
                              np.arange(-25,26)[None,:,None]*n)).astype('float32')
        patch = cv2.remap(frame,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        lum = cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(float)
        side = np.maximum(np.median(lum[:,:6],1),np.median(lum[:,-6:],1))
        contrast = lum-side[:,None]
        shaft = contrast[:60,16:35].max(1)
        if np.mean(shaft>38)<.68:
            continue
        mask = (contrast>35) & (lum>68)
        # A dark head against grass can have the opposite polarity to the shaft.
        green = patch[:,:,1].astype(float)-patch[:,:,2]
        grass = np.minimum(np.median(green[:,:6],1),np.median(green[:,-6:],1))
        mask |= (grass[:,None]>23) & (green<10) & (contrast < -12)
        mask[:,:9] = mask[:,42:] = False
        active = mask[:,12:39].sum(1)>=2
        gaps = np.flatnonzero(np.convolve(active.astype(int),np.ones(7),'valid')[60:] == 0)
        if not len(gaps):
            continue
        end = 60+gaps[0]
        if end<62 or end>160:
            continue
        yy,xx = np.where(mask[end-11:end])
        if len(xx)<25 or np.ptp(xx)<4 or np.ptp(xx)>30:
            continue
        # Require a broader terminal blob than the shaft cross section.
        density = len(xx)/11
        if density < 1.03*np.median(mask[15:55].sum(1)):
            continue
        pos = grid[end-11+round(yy.mean()),round(xx.mean())]
        if np.any(pos<5) or np.any(pos>=np.array(gray.shape[::-1])-5):
            continue
        quality = np.median(shaft)*np.linalg.norm(b-a)/(1+abs((a-wrist)@n)/unit)
        if quality > score:
            best,score = pos,quality
    return best


def follow(path, frames, track, size, length, start, finish):
    from yolo_club import boxes
    cap = cv2.VideoCapture(path,cv2.CAP_FFMPEG)
    detector = cv2.createLineSegmentDetector()
    hits = {}
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[start]))
        current = frames[start]
        for j in range(start,finish+1):
            while current < frames[j]:
                cap.grab()
                current += 1
            ok, frame = cap.read()
            current += 1
            if not ok:
                break
            scale = frame.shape[1]/size[0]
            wrist, unit = track[j]*scale,length*scale
            candidates = boxes(frame)
            shafts = [box for box,conf,cls in candidates if cls==0 and conf>.29
                      and np.linalg.norm(np.maximum(abs(box[:2]-wrist)-box[2:]/2,0)) < .55*unit]
            pos = None
            source = "CV"
            for box,conf,cls in candidates:
                if cls!=1 or conf<.14 or not .64*unit < np.linalg.norm(box[:2]-wrist)<2.6*unit:
                    continue
                if not any(np.linalg.norm(np.maximum(abs(box[:2]-s[:2])-s[2:]/2,0))<.2*unit
                           for s in shafts):
                    continue
                pos, source = box[:2], "YOLO"
                break
            if pos is None:
                pos = detect(frame,wrist,unit,detector)
            if pos is not None:
                cx,cy = np.rint(pos).astype(int)
                radius = max(10,round(length*scale*.32))
                tile = cv2.getRectSubPix(frame,(2*radius,2*radius),(float(cx),float(cy)))
                hits[j] = (pos/scale,cv2.cvtColor(tile,cv2.COLOR_BGR2RGB),source)
    finally:
        cap.release()
    # Reject isolated detections without nearby support in image space.
    return {j:h for j,h in hits.items() if any(
        0 < abs(k-j) <= 3 and np.linalg.norm(h[0]-other[0]) < length*.8*abs(k-j)
        for k,other in hits.items())}


def panel(pic, hits, frames, fps, size, track, indices, font):
    from PIL import Image, ImageDraw
    start,top,low,finish = indices
    out = Image.new("RGB",(900,1540),"#f2f5ed")
    draw = ImageDraw.Draw(out)
    def label(x,y,s,n=26,c="#103e34"):
        draw.text((x,y),s,font=font(n),fill=c,anchor="lt")
    label(45,28,"01    杆头与手腕轨迹",38)
    segments = bridge(hits,frames,fps,track)
    predicted = sum(b-a-1 for a,b in segments)
    label(495,35,f"检测 {len(hits)}   预测 {predicted}   共 {finish-start+1} 帧",25)
    # Keep both paths in exactly the same camera coordinates.
    points = np.vstack([track[start:finish+1],*[p[None] for p,_,_ in hits.values()]])
    w,h = size
    scale = min(810/w,980/h) if w>=h else min(810/w,980/min(h,np.ptp(points[:,1])+120))
    vh = min(h,980/scale)
    upper = np.clip((points[:,1].min()+points[:,1].max()-vh)/2,0,h-vh)
    factor = pic.height/h
    hero = pic.crop((0,round(upper*factor),pic.width,round((upper+vh)*factor))).resize(
        (round(w*scale),round(vh*scale)))
    pen = ImageDraw.Draw(hero,"RGBA")
    pen.rectangle((0,0,*hero.size),fill=(0,12,8,50))
    def point(p):
        return round(p[0]*scale),round((p[1]-upper)*scale)
    gold,blue = "#ffda37","#52dcff"
    pen.line([point(p) for p in track[start:finish+1]],blue,5,joint="curve")
    for curve in segments.values():
        dashed(pen,[point(p) for p in curve],"#ff7ea3")
    for j,(p,_,_) in hits.items():
        a,b = point(p)
        if j-1 in hits and frames[j]-frames[j-1]==1 :
            pen.line([point(hits[j-1][0]),(a,b)],gold,5)
        pen.ellipse((a-7,b-7,a+7,b+7),gold,"#382909",2)
    out.paste(hero,((900-hero.width)//2,98+(980-hero.height)//2))
    draw.line((48,1116,111,1116),"#d9aa00",6)
    label(125,1102,"杆头实测")
    dashed(draw,[(310,1116),(374,1116)],"#ec537c")
    label(390,1102,"杆头预测")
    draw.line((575,1116,638,1116),"#00a8cb",6)
    label(655,1102,"手腕轨迹")
    keys = list(hits)
    if keys:
        for i,k in enumerate(np.linspace(0,len(keys)-1,min(5,len(keys)),dtype=int)):
            j = keys[k]
            a = 48+i*163
            out.paste(Image.fromarray(hits[j][1]).resize((150,150)),(a,1160))
            draw.ellipse((a+40,1200,a+110,1270),outline=gold,width=2)
            label(a+25,1326,f"{frames[j]/fps:.2f} s",23)
    else:
        label(50,1220,"未能分辨杆头。请在明亮环境下拍摄，确保球杆全程入镜。")
    counts = [sum(a<=j<b for j in keys) for a,b in zip(indices,[top,low,finish+1])]
    label(46,1395,f"YOLO {sum(v[2]=='YOLO' for v in hits.values())} 帧   ·   上杆 {counts[0]} 帧      下杆 {counts[1]} 帧      收杆 {counts[2]} 帧",29)
    label(46,1460,("近击球段检测不连续，无法判定触球路径。" if
          not all(j in hits for j in range(low-1,low+2)) else "近击球位置仅供回看，不能精确定位触球时刻。")
          +" 黄圈为原帧局部。",24,"#537169")
    return out


def bridge(hits, frames, fps, track):
    """Short-gap interpolation in polar coordinates relative to the moving hands."""
    segments = {}
    keys = sorted(hits)
    for a,b in zip(keys, keys[1:]):
        dt = int(frames[b]-frames[a])
        if dt < 2 or dt/fps > .20:
            continue
        left,right = hits[a][0]-track[a],hits[b][0]-track[b]
        radii = np.linalg.norm([left,right],axis=1)
        if radii.min() < .32*radii.max():
            continue
        angles = np.arctan2([left[1],right[1]],[left[0],right[0]])
        delta = (angles[1]-angles[0]+np.pi)%(2*np.pi)-np.pi
        if abs(delta)>2.35:
            continue
        t = np.linspace(0,1,dt*6+1)
        angle = angles[0]+t*delta
        center = np.stack([np.interp(frames[a]+dt*t,frames[a:b+1],axis)
                           for axis in track[a:b+1].T],axis=1)
        radius = radii[0]+t*(radii[1]-radii[0])
        segments[a,b] = center+radius[:,None]*np.column_stack([np.cos(angle),np.sin(angle)])
    return segments


def dashed(pen, points, color):
    pts = np.asarray(points)
    dist = np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    def at(t):
        return tuple(round(np.interp(t,dist,axis)) for axis in pts.T)
    for t in np.arange(0,dist[-1],20):
        pen.line([at(t),at(t+11)],color,5)
