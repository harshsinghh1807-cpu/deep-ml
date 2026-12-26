import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    M= x.mean(dim=-1,keepdim=True)
    V=x.var(dim=-1,keepdim=True,unbiased=False)
    x=(x-M)/torch.sqrt(V+eps)
    return gamma*x+beta
