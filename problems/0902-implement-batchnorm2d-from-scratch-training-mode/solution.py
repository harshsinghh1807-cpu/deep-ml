import torch

def batchnorm2d(x, gamma, beta, eps=1e-5):
    M=x.mean(dim=(0,2,3), keepdim=True)
    V=x.var(dim=(0,2,3), keepdim=True, unbiased=False)
    x=(x-M)/torch.sqrt(V+eps)
    gamma=gamma.reshape(1,-1,1,1)
    beta=beta.reshape(1,-1,1,1)
    y=gamma*x+beta

    return y
