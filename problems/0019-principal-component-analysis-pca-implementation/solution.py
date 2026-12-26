import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    X= data
    M=data.mean(axis=0)
    S=data.std(axis=0)

    Z=(X-M)/S 
    C=np.cov(Z,rowvar=False)
    x,y= np.linalg.eigh(C) 
    x= x[::-1]         
    y=y[:,::-1]       
    b=y[:,:k]
     
    for i in range(k):
        if b[:,i][0]<0:
            b[:,i]*=-1
            

    return b