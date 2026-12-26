"""Convert the pinned YOLO11n checkpoint to tensor-only weights."""
import hashlib
import sys
from pathlib import Path
import torch
from torch import nn
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules.block import C2PSA, SPPF, PSABlock, DFL, C3k, Bottleneck, C3k2, Attention
from ultralytics.nn.modules import Detect, Conv, Concat, DWConv

source = Path(sys.argv[1])
if hashlib.sha256(source.read_bytes()).hexdigest() != 'b5cb4d15417b4d11a12a900e393803914f8a47be4f4c33736ae368886c8c4891':
    raise ValueError("Unexpected checkpoint")
with torch.serialization.safe_globals([DetectionModel, C2PSA, SPPF, PSABlock, DFL, C3k, Detect,
                                       Conv, Concat, DWConv, Bottleneck, C3k2, Attention,
                                       nn.Sequential, nn.Conv2d, nn.MaxPool2d, nn.Upsample,
                                       nn.Identity, nn.SiLU, nn.BatchNorm2d, nn.ModuleList]):
    model = torch.load(source, map_location="cpu", weights_only=True)["model"]
print(model.names)
torch.save(model.state_dict(), 'club11.weights')
