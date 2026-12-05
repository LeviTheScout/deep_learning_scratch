import numpy as np
from autograd import value

class tools:

    def one_hot(self, tensor, max_val):
        assert isinstance(tensor, value)
        indices = tensor.val.reshape(-1).astype(int)
        N = indices.shape[0]

        arr = np.zeros((N, max_val), dtype=np.float64)
        arr[np.arange(N), indices] = 1.0
        return value(arr)
