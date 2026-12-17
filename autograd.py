

import numpy as np


class value:

    def __init__(self,val, _prev=None):
        self.val=np.asarray(val,dtype=np.float64)
        self._prev=set(_prev) if _prev is not None else set()
        self._back=lambda : None
        self._grad=np.zeros_like(self.val)
    
    def __repr__(self):
        return f"{self.val}"
     
    @property 
    def shape(self):return self.val.shape

    @staticmethod
    def unbroadcast(grad,target_shape): #addition across samples.
        while grad.ndim>len(target_shape):
            grad=grad.sum(axis=0)

        for i, dim in enumerate(target_shape):
            if dim!=grad.shape[i]:
                grad=grad.sum(axis=i,keepdims=True)
        return grad

    def __add__(self,other):
        other= other if isinstance(other,value) else value(other)
        a=value(self.val+other.val, _prev=(self,other)) 
        def back():
            self._grad+=self.unbroadcast(a._grad,self.shape)
            other._grad+=self.unbroadcast(a._grad,other.shape)
        a._back=back
        return a

    def __radd__(self,other):
        other= other if isinstance(other,value) else value(other)
        return self+other
    
    def __mul__(self,other):
        other= other if isinstance(other,value) else value(other)
        a=value(self.val*other.val, _prev=(self,other)) 
        def back():
            self._grad+=self.unbroadcast(other.val*a._grad,self.shape)
            other._grad+=self.unbroadcast(self.val*a._grad,other.shape)
        a._back=back
        return a
    
    @property
    def T(self):
        a=value(np.swapaxes(self.val,-1,-2),_prev=(self,))
        def back():
            self._grad+=np.swapaxes(a._grad,-1,-2)
        a._back=back
        return a
    
    def __rmul__(self,other):
        other= other if isinstance(other,value) else value(other)
        return self*other

    def __matmul__(self,other):
        other= other if isinstance(other,value) else value(other)
        a=value(self.val @ other.val, _prev=(self,other))

        def back():
            self._grad+= self.unbroadcast(a._grad @ np.swapaxes(other.val,-1,-2),self.shape) 
            other._grad+= self.unbroadcast(np.swapaxes(self.val,-1,-2) @ a._grad, other.shape)
            # the inside @ dimension always match since the A@B will have same dimension as their output's derivative. 
            # outside (...,M,N) other than last two dim. we have other dimnesions based on number of samples, and we need to add
            # across them. 
        a._back=back
        return a
    
    def __rmatmul__(self,other): 
        other= other if isinstance(other,value) else value(other)
        return other@self
    
    def __neg__(self):
        return self*(-1.0)

    def __sub__(self,other):
        other= other if isinstance(other,value) else value(other)
        return self + (-other)
    def __rsub__(self,other):
        other= other if isinstance(other,value) else value(other)
        return other + (-self)

    def __pow__(self,other):
        assert isinstance(other,(int,float))
        a=value(self.val**other,_prev=(self,))
        def back():
            self._grad+=other*(self.val**(other-1))*a._grad
        a._back=back
        return a

    def __truediv__(self,other):
        other= other if isinstance(other,value) else value(other)
        return self*(other**(-1.0))
    def __rtruediv__(self,other):
        other= other if isinstance(other,value) else value(other)
        return other*(self**(-1.0))
    
    def log(self,base=np.e):
        denom=np.log(base)
        a=value(np.log(self.val)/denom,_prev=(self,))
        def back():
            self._grad+=(1/(self.val*denom))*a._grad
        a._back=back
        return a
    
    def exp(self):
        a=value(np.exp(self.val),_prev=(self,))
        def back():
            self._grad+=a.val*a._grad
        a._back=back
        return a
    
    def tanh(self):
        a=value(np.tanh(self.val),_prev=(self,))
        def back():
            self._grad+= (1-(a.val**2))*a._grad
        a._back=back
        return a
    
    def softmax(self,axis=-1):
        m = np.max(self.val, axis=axis, keepdims=True)
        exp_z = (self - m).exp()
        return exp_z / exp_z.sum(axis=axis, keepdims=True)


    def relu(self):
        a=value(np.maximum(0.0,self.val),_prev=(self,))
        def back():
            self._grad+=np.where(self.val>0 , a._grad,0.0)
        a._back=back
        return a

    def backward(self):
        topo_=[]
        visited=set()
        def topo_graph(v):
            if v not in visited:
                visited.add(v)
                for prev in v._prev:
                    topo_graph(prev)
                topo_.append(v)
        topo_graph(self) #calling this gives topo list.

        self._grad=np.ones_like(self.val) #Loss grad needs to be 1, otherwise everything will be zero
        for v in reversed(topo_):
            v._back()

    def sum(self,axis=None,keepdims=False):
        a=value(np.sum(self.val,axis=axis,keepdims=keepdims),_prev=(self,))
        def back():
            grad=a._grad
            if axis is not None and not keepdims:
                grad=np.expand_dims(grad,axis) 
            self._grad+=grad
        #sum reduces the dimnesion, so grad later, numpy takes care of dimnesion, it stretches.     
        a._back=back
        return a

    def mean(self,axis=None,keepdims=False):
        a=self.sum(axis=axis,keepdims=keepdims)
        return a/(self.val.size/a.val.size)
