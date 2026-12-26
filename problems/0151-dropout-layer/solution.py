import numpy as np

class DropoutLayer:
    def __init__(self, p: float):
        if p>=1 or p<0:
            raise ValueError("p should be between 0 to 1")
        self.p=p
        self.mask=None


    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if not training:
            return x
        self.mask=np.random.binomial(1,1-self.p,x.shape)
        return x*self.mask/(1-self.p)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        if self.mask is None:
            raise ValueError("No mask")
        return grad*self.mask/(1-self.p)