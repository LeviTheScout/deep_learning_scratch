import numpy as np
from autograd import value

class tools:

    def one_hot(self, x, max_val):
        assert isinstance(x,value)
        out=value(np.zeros((x.val.shape[0],max_val)),_prev=())
        for i in range(out.val.shape[0]):
            j=int(x.val[i])    
            out.val[i,j]=1
        return out
