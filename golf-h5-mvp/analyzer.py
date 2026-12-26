import coaching
import club
import io
import os
from functools import lru_cache
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def analyze(path):
    cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    rows, samples, frames = [], 0, []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not 1 <= fps <= 240 or count <= 0:
            raise ValueError("无法解码，请转换为 H.264 MP4")
        if count / fps > 20.05:
            raise ValueError("请将视频剪至 20 秒以内")
        stride = max(1, round(fps / 30))
        with mp.solutions.pose.Pose(model_complexity=1) as pose:
            for i in range(min(int(count), int(fps * 20))):
                if not cap.grab():
                    break
                if i % stride:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                samples += 1
                scale = min(1, 800 / max(frame.shape[:2]))
                frame = cv2.resize(frame, None, fx=scale, fy=scale)
                h, w = frame.shape[:2]
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if not result.pose_landmarks:
                    continue
                lm = result.pose_landmarks.landmark
                ids = (0,11,12,23,24,27,28,25,26,15,16)
                if min(lm[j].visibility for j in ids[:7]) < .5:
                    continue
                frames.append(i)
                rows.append([(lm[j].x*w, lm[j].y*h, lm[j].visibility) for j in ids])
    finally:
        cap.release()
    if len(rows) < max(6, samples * .35):
        raise ValueError("可识别的全身画面不足，请确保头、肩、髋和脚踝清晰入镜")
    return diagnose(np.asarray(rows), samples, path, np.array(frames), fps, (w,h))


def diagnose(data, samples, path, frames, fps, size):
    xy = data[:, :, :2]
    shoulders, hips, feet, wrists = [xy[:, j:j+2].mean(axis=1) for j in (1,3,5,9)]
    torso = shoulders - hips
    lengths = np.linalg.norm(torso, axis=1)
    # First sustained hand lift above the hips, then approximate return to hip height.
    lift = (wrists[:,1] < hips[:,1] - .25*lengths) & (data[:,9:,2].max(axis=1) > .45)
    peaks = np.flatnonzero(lift[:-1] & lift[1:])
    up = int(peaks[0]) if len(peaks) else 0
    window = max(6,round(.75*min(fps,30)))
    base = slice(max(0,up-window),up-max(2,window//4)) if up >= 6 else slice(0,min(7,len(data)))
    length = np.median(lengths[base])
    if length < 20:
        raise ValueError("人物过小，请靠近机位并保持全身入镜")
    width = np.median(abs(xy[base,1,0]-xy[base,2,0]))
    pelvis = np.median(abs(xy[base,3,0]-xy[base,4,0]))
    ratio = (width + pelvis) / length
    if .48 < ratio < .76:
        raise ValueError("机位偏斜，请从正面或沿目标线后方拍摄")
    dtl = ratio <= .48
    head = xy[:,0] - feet
    hip_x = hips[:,0] - feet[:,0]
    def span(x):
        return np.percentile(x,95) - np.percentile(x,5)

    if not dtl:
        if width < 15:
            raise ValueError("肩宽不足，请正对镜头站立")
        stance = np.median(abs(xy[base,5,0]-xy[base,6,0]))
        values = np.array([span(head[:,0]),span(head[:,1]),span(hip_x),stance])/width
    else:
        back = np.flatnonzero((np.arange(len(data)) > up+1) &
                              (wrists[:,1] >= hips[:,1] - .15*lengths) &
                              (data[:,9:,2].max(axis=1) > .45))
        if up < 6 or not len(back):
            raise ValueError("后方视角未识别到完整动作，请保留准备站姿、上杆和下杆")
        swing = slice(base.start, int(back[0])+1)
        tilt = np.degrees(np.arctan2(abs(torso[:,0]),-torso[:,1]))
        knees = xy[base,7:9]
        thigh, shin = xy[base,3:5]-knees, xy[base,5:7]-knees
        cosine = (thigh*shin).sum(axis=2) / np.maximum(
            np.linalg.norm(thigh,axis=2)*np.linalg.norm(shin,axis=2),1e-6)
        flex = 180 - np.degrees(np.arccos(np.clip(cosine,-1,1)))
        good = data[base,7:9,2] >= .5
        if not good.any():
            raise ValueError("起始膝盖被遮挡，请保持双腿入镜")
        forward = np.sign(np.median(torso[base,0]))
        advance = forward*(hip_x[swing]-np.median(hip_x[base]))
        values = [span(tilt[swing]), max(0,np.percentile(advance,95))/length,
                  np.median(flex[good]), span(head[swing,0])/length]
    body = report(values, len(data), samples, dtl)
    if up >= 6:
        body = trajectory(body, path, frames, fps, size, data, hips, feet, length, up, dtl, values)
    out = io.BytesIO()
    body.save(out, "PNG")
    return out.getvalue()


@lru_cache(maxsize=12)
def font(size):
    for name in (os.getenv("GOLF_FONT"), "/System/Library/Fonts/STHeiti Medium.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "C:/Windows/Fonts/msyh.ttc"):
        if name and Path(name).is_file():
            return ImageFont.truetype(name, size, index=2 if "NotoSansCJK" in name else 0)
    raise ValueError("请在服务器配置 GOLF_FONT 中文字体")


def report(values, valid, total, dtl):
    green, lime, muted = "#103e34", "#dafa83", "#537169"
    im = Image.new("RGB", (900, 1550), "#f2f5ed")
    draw = ImageDraw.Draw(im)

    def label(x, y, text, size, color=green):
        draw.text((x,y), text, fill=color, font=font(size), anchor="lt")

    draw.rectangle((0,0,900,310), green)
    label(56,52,"SWING LAB     /     " + ("后方视角   DTL" if dtl else "正面视角   FACE ON"),28,lime)
    label(52,118,"挥杆诊断报告",72,"white")
    label(56,235,f"有效采样  {valid} / {total} 帧     ·     以准备时的{'躯干长度' if dtl else '肩宽'}为 100%",29,"white")
    rules = [
        ("头部横向移动", .45, "回看上杆时头部是否随身体大幅侧移。"),
        ("头部上下起伏", .3, "慢放检查下杆时是否过早起身。"),
        ("髋部横向移动", .65, "对照双脚位置，检查转髋时是否过度侧滑。"),
        ("起始站距", 1.6, "结合球杆长度，检查双脚间距是否合适。")
    ]
    if dtl:
        rules = [
            ("躯干前倾角变化", 15, "慢放下杆，观察胸口是否提前抬起。"),
            ("髋部向前移动", .20, "对照准备时的臀线，检查髋部是否靠近球。"),
            ("准备时膝屈角", 35, "检查站姿是否过蹲或膝盖过直。"),
            ("头部前后移动", .25, "观察上杆到下杆时头部与球的距离。")
        ]
    for i, (v, (name, high, tip)) in enumerate(zip(values, rules)):
        y = 346 + i*247
        flag = v > high or (not dtl and i == 3 and v < .8) or (dtl and i == 2 and v < 10)
        draw.rounded_rectangle((42,y,858,y+225),28,"white")
        label(76,y+36,name,38)
        label(648,y+35,(f"{v:.1f}°" if dtl and i in (0,2) else f"{v:.0%}"),45)
        draw.rounded_rectangle((76,y+105,824,y+115),5,"#e7eee8")
        draw.rounded_rectangle((76,y+105,76+max(10,int(748*min(v/(high*1.5),1))),y+115),5,
                               "#dd852e" if flag else "#279678")
        label(76,y+150,("建议复查  " if flag else "练习提示  ")+tip,27,muted)
    label(55,1360,"如何读图",32)
    label(55,1418,"后方分析从准备到双手回落至髋部附近，位移以脚踝为参照。" if dtl else "移动量取整段视频第 5 至 95 百分位之差，站距取两脚踝横距。",25,muted)
    label(55,1466,"橙色表示超出经验范围。二维估算受机位和收杆影响，仅供练习参考。",23,muted)
    return im


def trajectory(body, path, frames, fps, size, data, hips, feet, length, up, dtl, values):
    hands = data[:,9:]
    weights = hands[:,:,2] ** 2
    raw = (hands[:,:,:2]*weights[:,:,None]).sum(1)/weights.sum(1,keepdims=True).clip(.001)
    track = raw.copy()
    track[1:-1] = (raw[:-2]+2*raw[1:-1]+raw[2:])/4
    x,y = track.T
    rate = min(fps,30)
    # First return to hip level, then local low point before follow-through.
    returns = np.flatnonzero((np.arange(len(y)) > up+1) & (y >= hips[:,1]-.16*length))
    if not len(returns):
        return body
    r = returns[0]
    low = r + np.argmax(y[r:r+max(2,round(rate*.2))])
    top = up + np.argmin(y[up:low])
    end = min(len(y),low+round(rate*1.1))
    finish = low + np.argmin(y[low:end])
    start = up
    while start > 1 and frames[up]-frames[start] < fps*1.3:
        if np.linalg.norm(track[start]-track[start-2]) < .045*length:
            break
        start -= 1
    section = slice(start,finish+1)
    if (top-start < 3 or low-top < 3 or finish-low < 2 or
            min(y[start],y[low])-y[top] < .6*length or
            y[low]-y[finish] < .35*length or
            np.max(np.diff(frames[section]))/fps > .14 or
            np.min(hands[section,:,2].max(axis=1)) < .35):
        return body
    # Compare horizontal positions at equal heights within the overlapping range.
    levels = np.linspace(y[top],min(y[start],y[low]),11)[1:-1]
    def crossing(a,b):
        order = np.argsort(y[a:b])
        return np.interp(levels,y[a:b][order],x[a:b][order])
    gap = np.mean(abs(crossing(start,top+1)-crossing(top,low+1)))/length
    width = np.ptp(x[start:low+1])/length
    tempo = (frames[top]-frames[start])/(frames[low]-frames[top])
    height = (hips[top,1]-y[top])/length
    indices = [start,top,low,finish]
    pics = []
    cap = cv2.VideoCapture(path,cv2.CAP_FFMPEG)
    try:
        for j in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames[j]))
            ok, frame = cap.read()
            if not ok:
                return body
            pics.append(Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()

    green, muted = "#103e34","#537169"
    im = Image.new("RGB",(900,body.height+1690),"#f2f5ed")
    im.paste(body.crop((0,0,900,310)))
    im.paste(body.crop((0,311,900,1550)),(0,2001))
    draw = ImageDraw.Draw(im)
    def label(a,b,text,n=28,color=green):
        draw.text((a,b),text,font=font(n),fill=color,anchor="lt")
    def crop(pic,j,w,h):
        scale = pic.width/size[0]
        ch = min(size[1],size[0]*h/w,max(length*4.25,(feet[j,1]-data[j,0,1])*1.44))
        if (w,h) == (380,330):
            ch = min(size[1],size[0]*h/w,max(ch,(feet[j,1]-min(data[j,0,1],y[j]))*1.27))
        cw = ch*w/h
        left = np.clip(hips[j,0]-cw*.5,0,size[0]-cw)
        upper = np.clip(feet[j,1]-ch*.88,0,size[1]-ch)
        if (w,h) == (380,330):
            upper = np.clip((feet[j,1]+min(data[j,0,1],y[j]))*.5-ch*.5,0,size[1]-ch)
        box = tuple(round(v*scale) for v in (left,upper,left+cw,upper+ch))
        return pic.crop(box).resize((w,h)),lambda k: (round((x[k]-left)*w/cw),round((y[k]-upper)*h/ch))

    label(45,355,"02    手腕挥杆轨迹",38)
    hero, point = crop(pics[0],start,810,760)
    overlay = ImageDraw.Draw(hero,"RGBA")
    overlay.rectangle((0,0,810,760),fill=(0,12,8,52))
    for k in range(10,810,24):
        overlay.line((k,point(start)[1],k+12,point(start)[1]),"white",2)
    colors = ["#38adff","#ff903f","#67f999"]
    for i,color in enumerate(colors):
        pts = [point(k) for k in range(indices[i],indices[i+1]+1)]
        overlay.line(pts,(0,0,0,145),11,joint="curve")
        overlay.line(pts,color,7,joint="curve")
        for a,b in pts[::2]:
            overlay.ellipse((a-4,b-4,a+4,b+4),color)
        a,b = pts[-1]
        overlay.ellipse((a-9,b-9,a+9,b+9),color,"white",3)
    im.paste(hero,(45,420))
    for i,title in enumerate(["上杆","下杆","收杆","准备手高"]):
        a = 48+190*i
        draw.rounded_rectangle((a,1215,a+40,1225),5,(colors+["#89978d"])[i])
        label(a+53,1205,title,26)
    for i,(pic,j,title) in enumerate(zip(pics,indices,["准备","上杆顶点","近击球","收杆"])):
        a = 45+i*205
        im.paste(crop(pic,j,195,264)[0],(a,1270))
        label(a,1552,title,26)
        label(a,1590,f"{frames[j]/fps:.2f} s",23,muted)
    metrics = [("同高轨迹间距",f"{gap:.0%}"),("弧线宽度",f"{width:.0%}"),
               ("顶点高于髋部",f"{height:.0%}"),("上杆 / 下杆",f"{tempo:.1f} : 1")]
    draw.rounded_rectangle((42,1650,858,1890),26,"white")
    for i,(key,value) in enumerate(metrics):
        a,b = 70+i%2*395,1680+i//2*65
        label(a,b,key,26,muted)
        label(a+205,b,value,31)
    label(70,1818,"回看上下杆分离处，结合杆面与球路判断是否需要调整。" if gap>.15 else
          "上下杆路径较接近，可对比多次挥杆的节奏是否稳定。",25)
    label(45,1910,"轨迹按手腕可见度加权，百分比以躯干长为准。近击球为估计帧。",23,muted)
    label(45,1960,"03    身体姿态分析",36)
    hits = club.follow(path,frames,track,size,length,start,finish)
    detail = club.panel(pics[0],hits,frames,fps,size,track,indices,font)
    photos = [crop(pic,j,380,330)[0] for pic,j in zip(pics,indices)]
    guide = coaching.compare(photos,indices,data,frames,fps,dtl,values,font)
    full = Image.new("RGB",(900,im.height+detail.height+guide.height))
    full.paste(im.crop((0,0,900,310)))
    full.paste(detail,(0,310))
    full.paste(im.crop((0,310,900,im.height)),(0,310+detail.height))
    full.paste(guide,(0,im.height+detail.height))
    return full
