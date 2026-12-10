import numpy as np
from autograd import value

class Loss:

    def __init__(self):

        return

    def mse(self,y_pred,y_true):
        y_true=y_true if isinstance(y_true,value) else value(y_true)
        assert isinstance(y_pred,value)

        return ((y_pred-y_true)**2).mean()

    def cross_entropy(self,y_pred,y_true):
        # this is wrong. need to be corrected before use.
        y_true=y_true if isinstance(y_true,value) else value(y_true)
        assert isinstance(y_pred,value)
        classes=np.unique(y_pred.val)
        m=np.max(y_pred.val,axis=-1,keepdims=True)
        log_softmax=(y_pred-m)-(y_pred-m).exp()).sum(axis=-1,keepdims=True).log()
        return -(Y*log_softmax).sum(axis=-1).mean()

