

import numpy as np


class value:

    def __init__(self,val, _prev):
        self.val=val
        self._prev=set(_prev)
        self._back=lambda
        self._grad=0
        
    
    def __repr__(self):
        print(value)

    def __add__(self,other):
        a=value(self.val+other.val, _prev=(self,other))
        
        def back():
            self._grad=1.0*a._grad
            other._grad=1.0*a._grad
        a._back=back

        return a

    def __exp__(self,other):
        assert other isinstance (int,float)
        a=value(self.val**other,_prev=(self,))
        def back():
            self._grad=other*(self.val**(other-1))*a._grad
        a._back=back

        return a

    def __div__(self,other):
        a=value(self*(other**(-1.0)))
        return a

    def __subtract__(self,other):
        a=value(self.val-other.val,_prev=(self,other))
        def back():
            self.grad=1.0*a._grad
            other.grad=(-1.0)*a._grad
        a._back=back
        return a

    def __mult__(self,other):
        a=value(self.val * other.val, _prev=(self,other))
        def back():
            self._grad=other.val*a._grad
            other._grad=self.val*a._grad
        a._back=back
        return a
    def tanh(self):
        a=value(np.tanh(self.val),_prev=(self,))
        def back():
            self._grad= ()*a._grad
        a._back=back
        return a
    
    def relu(self):
        return

    def backward():
        topo_=[]
        visited=set()
        def topo_graph(v):
            if v not in visited:
                visited.add(v)
                for prev in v._prev:
                    topo_graph(prev)
                topo_.append(v)
        topo_graph(self) #calling this gives topo list.

        self.grad=1.0 #Loss grad needs to be 1, otherwise everything will be zero
        for v in reversed(topo_):
            v._back()
            
