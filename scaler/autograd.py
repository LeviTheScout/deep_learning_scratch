

import numpy as np


class value:

    def __init__(self,val, _prev=None):
        self.val=val
        self._prev=set(_prev) if _prev is not None else set()
        self._back=lambda : None
        self._grad=0
        
    
    def __repr__(self):
        return f"{self.val}"

    def __add__(self,other):
        other= other if isinstance(other,value) else value(other)
        a=value(self.val+other.val, _prev=(self,other)) 
        
        def back():
            self._grad+=1.0*a._grad
            other._grad+=1.0*a._grad
        a._back=back
        return a

    def __radd__(self,other):
        return self+other
    
    def __mul__(self,other):
        other= other if isinstance(other,value) else value(other)
        a=value(self.val * other.val, _prev=(self,other))
        def back():
            self._grad+=other.val*a._grad
            other._grad+=self.val*a._grad
        a._back=back
        return a
    
    def __rmul__(self,other): 
        return self*other
    
    def __neg__(self):
        return self*(-1.0)

    def __sub__(self,other):
        return self + (-other)
    def __rsub__(self,other):
        return other + (-self)

    def __pow__(self,other):
        assert isinstance(other,(int,float))
        a=value(self.val**other,_prev=(self,))
        def back():
            self._grad+=other*(self.val**(other-1))*a._grad
        a._back=back
        return a

    def __truediv__(self,other):
        return self*(other**(-1.0))
    def __rtruediv__(self,other):
        return other*(self**(-1.0))

    def tanh(self):
        a=value(np.tanh(self.val),_prev=(self,))
        def back():
            self._grad+= (1-(a.val**2))*a._grad
        a._back=back
        return a
    
    def relu(self):
        a=value( 0 if self.val<0 else self.val,_prev=(self,))
        def back():
            self._grad+=1.0*a._grad if self.val>0 else 0.0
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

        self._grad=1.0 #Loss grad needs to be 1, otherwise everything will be zero
        for v in reversed(topo_):
            v._back()
            
