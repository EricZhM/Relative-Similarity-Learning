import hashlib, os, random
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torchvision.models import resnet18
from .cnn import MNISTCNN

def setup(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class TemperatureCNN(MNISTCNN):
    def logits(self, x):
        for layer in list(self.children())[:-1]:
            x = layer(x)
        return x

    def forward(self, x, temperature=1.0):
        return torch.softmax(self.logits(x) / temperature, dim=-1)


def state_digest(model, backbone_only=False):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        if backbone_only and key.startswith("9."):
            continue
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class CIFARResNet(torch.nn.Module):
    def __init__(self):
        super().__init__();self.net=resnet18(weights=None,num_classes=10)
        self.net.conv1=torch.nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
        self.net.maxpool=torch.nn.Identity()
    def forward(self,x):return self.net(x).softmax(-1)


def model_for(dataset):return CIFARResNet() if dataset=='CIFAR10' else TemperatureCNN()

