import numpy as np

def svd_2x2(A: np.ndarray) -> tuple:
    x,y= np.linalg.eigh(A.T@A)
    x=x[::-1]
    y=y[:,::-1]
    s=np.sqrt(x)
    V=y.T
    U=np.zeros((2,2))
    U[:,0]=A@y[:,0]/s[0]
    U[:,1]=A@y[:,1]/s[1]

    return U,s,V
