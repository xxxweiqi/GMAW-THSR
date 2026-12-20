import sys
import platform
import pandas as pd
import numpy as np
import scipy
import torchvision
import torch
import yaml
from PIL import Image
from .utils import ROOT, digest, config


def environment():
    c = config()
    return dict(python=platform.python_version(),exe=sys.executable,torch=str(torch.__version__),
                torchvision=str(torchvision.__version__),numpy=np.__version__,pandas=pd.__version__,
                scipy=scipy.__version__,pillow=Image.__version__,yaml=yaml.__version__,
                cuda_build=torch.version.cuda,available=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                resnet_sha256=digest(ROOT/c['visual_weights']))


if __name__=='__main__':
    print(environment())
