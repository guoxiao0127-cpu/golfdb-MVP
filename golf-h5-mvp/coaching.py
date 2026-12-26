"""Illustrative 2D joint layouts, not measured professional poses."""
from PIL import Image, ImageDraw, ImageOps
import numpy as np

# Head, shoulders, hips, knees, ankles, elbows, grip, club tip.
SIDE = [
 [(207,67),(176,95),(190,99),(136,172),(146,175),(158,235),(170,236),(145,299),(155,301),(186,142),(199,146),(207,191),(279,305)],
 [(205,70),(207,105),(151,95),(153,169),(133,178),(170,230),(162,236),(156,300),(144,302),(163,83),(117,111),(122,57),(27,12)],
 [(203,72),(159,85),(201,106),(131,171),(156,172),(146,233),(178,234),(144,302),(158,294),(180,135),(210,148),(218,191),(279,305)],
 [(187,50),(151,84),(207,85),(157,164),(185,166),(158,233),(198,224),(158,302),(168,283),(123,44),(178,34),(146,64),(279,130)]]
FRONT = [
 [(190,52),(148,88),(232,88),(161,169),(219,169),(148,235),(232,235),(135,300),(245,300),(161,143),(219,143),(190,191),(204,305)],
 [(188,64),(171,83),(210,110),(157,165),(207,173),(139,233),(204,232),(135,300),(245,300),(117,105),(155,75),(106,50),(253,25)],
 [(184,62),(160,105),(224,80),(180,175),(227,162),(190,232),(232,231),(143,292),(245,300),(174,151),(225,138),(211,189),(204,305)],
 [(210,48),(185,82),(234,85),(197,165),(235,166),(198,225),(238,232),(151,287),(245,300),(228,34),(274,55),(241,62),(101,135)]]

def demo(stage, side, flip):
    pts = (SIDE if side else FRONT)[stage]
    pic = Image.new("RGB",(760,660),"#e0efe4")
    d = ImageDraw.Draw(pic)
    def line(ids,color,width):
        d.line([(2*pts[i][0],2*pts[i][1]) for i in ids],color,width*2,joint="curve")
    def dot(i,r,color):
        x,y = pts[i]
        d.ellipse(((x-r)*2,(y-r)*2,(x+r)*2,(y+r)*2),fill=color)
    d.line((80,613,680,613),"#aacbb7",3)
    d.polygon([(2*pts[i][0],2*pts[i][1]) for i in (1,2,4,3)],fill="#afd9c3")
    line([11,12],"#54756b",3)
    dot(12,5,"#345f50")
    for ids,col in [([1,3,5,7],"#74b298"),([1,9,11],"#74b298"),([1,2,4,3],"#145748"),
                    ([4,6,8],"#145748"),([2,10,11],"#145748")]:
        line(ids,col,8)
    x,y = np.mean(pts[1:3],axis=0)
    d.line((x*2,y*2,pts[0][0]*2,pts[0][1]*2),"#145748",16)
    dot(0,21,"#145748")
    for i in range(1,12):
        dot(i,7,"#145748")
        dot(i,4,"#ffffff")
    highlight = [6,11,4,8][stage]
    dot(highlight,10,"#126b50")
    dot(highlight,6,"#d4ff62")
    if flip:
        pic = ImageOps.mirror(pic)
    return pic.resize((380,330),Image.Resampling.LANCZOS)


def lessons(values,side):
    a,b,c,d = values
    if side:
        if c<10:
            yield f"准备膝屈约 {c:.1f}°，可能偏直","先从髋部前倾，再放松双膝。试着小幅屈伸，停在能轻松转身的位置。"
        elif c>35:
            yield f"准备膝屈约 {c:.1f}°，可能过深","从站直开始，臀部稍向后移，减少下蹲幅度，让双臂自然下垂。"
        if b>.20:
            yield f"髋部向前移动约 {b:.0%}","空挥时让臀部轻触椅背，慢慢转髋，观察下杆时是否突然远离椅背。"
        if a>15:
            yield f"躯干前倾角变化约 {a:.1f}°","双手交叉搭肩，缓慢转身再回到准备位置，观察胸口是否过早抬高。"
        if d>.25:
            yield f"头部前后移动约 {d:.0%}","固定机位做半挥杆，比较准备和下杆时头部与球的距离，避免刻意锁头。"
    else:
        if not .8<=d<=1.6:
            yield f"站距约为肩宽的 {d:.0%}","试着稍微"+("加宽" if d<.8 else "收窄")+"站距，做三次半挥杆，比较哪种站姿收杆更稳。"
        if a>.45:
            yield "头部横向移动较大","对照背景竖线慢做上杆，观察头部是否跟随髋部一起大幅侧移。"
        if b>.30:
            yield "头部起伏较大","先只做到半挥杆，比较准备和回到球位时头顶高度，允许收杆自然起身。"
        if c>.65:
            yield "髋部横移较大","对镜做慢速转髋，观察髋部是在转动还是整个人向一侧滑动。"


def compare(pics,indices,data,frames,fps,side,values,font):
    tips = list(lessons(values,side)) or [("本次未触发姿态提醒","用同一支球杆连续做三次慢挥，比较准备姿势和收杆平衡能否重复。")]
    im = Image.new("RGB",(900,2180+225*len(tips)),"#f2f5ed")
    pen = ImageDraw.Draw(im)
    def text(x,y,s,n=28,color="#103e34"):
        pen.text((x,y),s,font=font(n),fill=color,anchor="lt")
    text(45,28,"04    关键动作对照",38)
    text(45,95,"左侧为视频原帧，右侧为教学示意。亮点标出观察位置。",26)
    text(45,142,"你的动作",28)
    text(466,142,"参考骨架  /  "+("后方" if side else "正面"),28)
    start,top,_,_ = indices
    flip = (data[start,1:3,0].mean()<data[start,3:5,0].mean() if side else
            data[top,9:,0].mean()>data[top,3:5,0].mean())
    cues = ["从髋部前倾，双膝微屈，手臂自然垂下。","随转肩抬起双手，不必刻意追求高度。",
            "让髋部转开，观察身体有没有提前站起。","身体转向目标，试着平衡停住两秒。"]
    for i,(pic,j,title) in enumerate(zip(pics,indices,["准备","上杆顶点","近击球","收杆"])):
        y = 196+i*458
        im.paste(pic,(44,y))
        im.paste(demo(i,side,flip),(470,y))
        text(45,y+349,title+"   "+f"{frames[j]/fps:.2f} 秒",27)
        text(45,y+393,cues[i],29)
    text(45,2035,"05    本次练习",38)
    text(45,2100,"用相同机位复拍对照。骨架仅作示意，无需逐点模仿。",25)
    for i,(title,drill) in enumerate(tips):
        y = 2150+i*225
        pen.rounded_rectangle((40,y,860,y+205),24,"white")
        text(70,y+27,title,32)
        for k in range(0,len(drill),25):
            text(70,y+92+42*(k//25),drill[k:k+25],28,"#43665b")
    return im
