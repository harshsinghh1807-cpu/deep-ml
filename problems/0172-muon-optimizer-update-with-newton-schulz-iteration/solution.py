import numpy as np

def newtonschulz5(G: np.ndarray, steps=5, eps=1e-7) -> np.ndarray:
    a=3.4445
    b=-4.7750
    c=2.0315
    isTrue=False
    if G.shape[0]>G.shape[1]:
        G=G.T
        isTrue=True
    X=G/(np.linalg.norm(G)+eps)
    
    for i in range(steps):
        A=X@X.T
        X=a*X+(b*A+c* A@A)@X

    if isTrue:
        return X.T
    else:
        return X

def muon_update(theta: np.ndarray, grad: np.ndarray, B_prev: np.ndarray, mu: float, lr: float) -> tuple:
    B_new=mu*B_prev+grad
    O=newtonschulz5(B_new)
    theta_new=theta-lr*O
    return theta_new,B_new,O