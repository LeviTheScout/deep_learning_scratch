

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


    def backward():
        topo_=[]
        visited=set()
        def topo_graph(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    topo_graph(child)
        order=topo_graph(self)

        return order


class neuron:

    def __init__(self,nin):
        self.w=[self.value(np.random.uniform(-1,1),_prev=()) for _ in range(nin)]
        self.b=np.random.uniform(-1,1)

    def __call__(x):
        out=self.b
        for (xi,wi) for list(zip(x,self.w)):
            out+=xi*wi
        return out.tanh()

class layer:

    def __init__(self,nin,nout):
        self.neurons=[neuron(nin) for _ in range(nout)]

    def __call__(x):
        out=[]
        for i in range(len(self.nin)):
            out.append(self.neurons[i](x))
        
        return out
    


class mlp:

    def __init__(self,nin,lnins):
        self.layers=[layer(nin,lnins[0])]

        for i in range(1,len(lnins)):
            self.layers.append(layer(lnins[i-1],lnins[i]))

    def __call__(x):
        out=[]
        for i in range(len(self.lnins)):
            x=layer(x)
        return x


