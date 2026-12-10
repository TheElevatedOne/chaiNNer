"""ONNX test model with many layer types for Convert To NCNN parity. usage: python make_onnx_exotic.py OUT_DIR"""
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
class A(nn.Module):  # image-to-image with many layer types
    def __init__(s):
        super().__init__()
        s.c1 = nn.Conv2d(3, 16, 3, padding=1); s.bn = nn.BatchNorm2d(16)
        s.dw = nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False)
        s.ct = nn.ConvTranspose2d(16, 8, 4, stride=2, padding=1)
        s.c2 = nn.Conv2d(8, 12, 3, padding=1, dilation=1, stride=2)
        s.inorm = nn.InstanceNorm2d(12, affine=True)
        s.c3 = nn.Conv2d(12, 12, 1); s.prelu = nn.PReLU(12)
        s.up = nn.Conv2d(12, 3 * 4, 3, padding=1)
        s.se = nn.Linear(12, 12)
        s.fin = nn.Conv2d(6, 3, 1)
        for m in s.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.uniform_(-0.2, 0.2); m.running_var.uniform_(0.5, 1.5); m.weight.data.uniform_(0.5, 1.5)
            if isinstance(m, nn.InstanceNorm2d):
                m.weight.data.uniform_(0.5, 1.5); m.bias.data.uniform_(-0.1, 0.1)
    def forward(s, x):
        y = F.leaky_relu(s.bn(s.c1(x)), 0.1)
        y = F.hardtanh(s.dw(y), 0, 6) / 6 + y
        y = F.relu(s.ct(y))
        y = F.max_pool2d(y, 3, 1, 1) + F.avg_pool2d(y, 3, 1, 1)
        y = F.elu(s.c2(y))
        y = s.inorm(y)
        pass
        y = s.prelu(s.c3(y))
        g = F.adaptive_avg_pool2d(y, 1).flatten(1)
        g = torch.sigmoid(s.se(g)).view(-1, 12, 1, 1)
        y = y * g
        y = torch.tanh(y) * 0.5 + y.clamp(-1, 1)
        y = F.pixel_shuffle(s.up(y), 2)
        y = torch.cat([y * 0.5, y], 1)
        return F.interpolate(s.fin(y), scale_factor=2, mode="nearest")
m = A().eval()
x = torch.rand(1, 3, 32, 32)
for op in (11, 13):
    torch.onnx.export(m, x, f"{__import__('sys').argv[1]}/exotic_op{op}.onnx", opset_version=op, input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}})
print("ok")
