import numpy as np

def rmsprop_update(params: list[float], grads: list[float], cache: list[float], 
                   lr: float = 0.01, beta: float = 0.9, epsilon: float = 1e-8) -> tuple[list[float], list[float]]:
    params = np.array(params,dtype=float) #convert to array first
    grads = np.array(grads,dtype=float)
    cache = np.array(cache,dtype=float)
    cache=beta*cache+(1-beta)*grads**2
    params= params-lr*grads/(np.sqrt(cache) +epsilon)

    return params.tolist(),cache.tolist()