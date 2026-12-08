#!/usr/bin/env python3
import torch
import torchvision
from torchvision import transforms
import numpy as np
import argparse
from timeit import default_timer as timer
from packaging.version import parse
from torchvision.datasets import MNIST

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, nargs="?", default="tfc-w1a1.onnx")
parser.add_argument("--samples", type=int, default=1)
args = parser.parse_args()

# Because Brevitas is using "MirrorMNIST" instead of "MNIST"
class MirrorMNIST(MNIST):

    if parse(torchvision.__version__) < parse('0.9.1'):

        resources = [(
            "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
            "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
                     (
                         "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
                         "d53e105ee54ea40749a09fcbcd1e9432"),
                     (
                         "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
                         "9fb629c4189551a2d022fa330f9573f3"),
                     (
                         "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
                         "ec29112dd5afa0611ce80d1b7f02629c")]

builder = MirrorMNIST
test_set = builder(root="./data",
                   train=False,
                   download=True, # downloads it, if MirrorMNIST hasn't been used by brevitas before
                   transform=transforms.Compose([
                       transforms.ToTensor()
                       ]))

from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx

model = ModelWrapper(args.model)

idict = {}
total = 0
# go through the amount of selected samples of the dataset and measure the time
for sample in range(args.samples):
    idict["global_in"] = test_set.data[sample].reshape(1,1,28,28).numpy().astype("float32")
    start = timer()
    odict = execute_onnx(model, idict)
    end = timer()
    total += end - start

print("Inference of {} samples took {:.2f} seconds".format(args.samples, total))
total /= args.samples
print("On average inference took {:.4f} seconds".format(total))
