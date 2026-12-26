import numpy as np

def prelu_forward(x: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    return np.maximum(x,0)+alpha*np.minimum(x,0)



def prelu_backward(x: np.ndarray, alpha: float, grad_output: np.ndarray) -> tuple[np.ndarray, float]:
    grad_x=grad_output*((x>0) +alpha*(x<=0))
    grad_alpha=np.sum(grad_output*x*(x<=0))
    return grad_x,grad_alpha


    