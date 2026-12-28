# the torch executer CUDA / CPU
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
# config ssh if you have remote GPU/cuda.
