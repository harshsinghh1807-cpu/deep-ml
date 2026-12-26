import numpy as np


def bn_backward(X, gamma, dY, eps=1e-5):
    X_1=X
    M=X.mean(axis=0)
    V=X.var(axis=0)
    X=(X-M)/np.sqrt(V+eps)
    m=X.shape[0]
    dX=(m*(dY*gamma)- (dY*gamma).sum(axis=0))/(m*np.sqrt(V+eps)) - (X_1-M)*(((dY*gamma)*(X_1-M)).sum(axis=0))/(m*np.sqrt(V+eps)*(V+eps))
    dgamma= (dY*X).sum(axis=0)
    dbeta= dY.sum(axis=0)
    
    
    return dX,dgamma,dbeta
