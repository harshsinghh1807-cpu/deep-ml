import torch

def momentum_step(w, grad, v, lr, mu):
    v_1=mu*v+grad
    w_1 =w-lr*v_1
    return w_1,v_1
