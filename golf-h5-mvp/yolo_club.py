import os
from pathlib import Path
from threading import Lock
import cv2
import numpy as np

os.environ["YOLO_OFFLINE"] = "true"
import torch
from ultralytics.nn.tasks import DetectionModel

torch.set_num_threads(3)
lock = Lock()
net = DetectionModel('yolo11n.yaml', nc=2, verbose=False)
net.load_state_dict(torch.load(Path(__file__).with_name('club11.weights'), map_location='cpu', weights_only=True))
net.eval()


@torch.inference_mode()
def boxes(frame, side=800):
    h,w = frame.shape[:2]
    ratio = side/max(h,w)
    image = cv2.resize(frame,(round(w*ratio),round(h*ratio)))
    dh,dw = (-np.array(image.shape[:2]))%32
    image = cv2.copyMakeBorder(image,0,int(dh),0,int(dw),cv2.BORDER_CONSTANT,value=(114,114,114))
    tensor = torch.from_numpy(image[:,:,::-1].copy()).permute(2,0,1).float()[None]/255
    with lock:
        raw = net(tensor)[0][0].T.numpy()
    scores = raw[:,4:].max(axis=1)
    keep = cv2.dnn.NMSBoxes(raw[:,:4]*[1,1,1,1]-raw[:,[2,3,2,3]]*[.5,.5,0,0],scores,.08,.45)
    return [(raw[i,:4]/ratio, float(scores[i]), int(raw[i,4:].argmax())) for i in keep]
