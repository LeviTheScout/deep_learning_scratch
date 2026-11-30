from autograd import value
import numpy as np
class Module:

    def zero_grad(self):
        for p in self.parameters():
            p._grad=0.0

    def parameters(self):
        return []
    

class neuron(Module):

    def __init__(self,nin,non_lin=True):
        self.w=[value(np.random.uniform(-1,1),_prev=()) for _ in range(nin)]
        self.b=value(np.random.uniform(-1,1))
        self.non_lin=non_lin

    def __call__(self,x):
        out=self.b
        for (xi,wi) in zip(x,self.w):
            out+=xi*wi
        return out.tanh() if self.non_lin else out

    def parameters(self):
        return self.w+[self.b]


class layer(Module):

    def __init__(self,nin,nout,non_lin=True):
        self.nin=nin
        self.nout=nout
        self.neurons=[neuron(nin,non_lin=non_lin) for _ in range(nout)]

    def __call__(self,x):
        out=[]
        for i in range(self.nout):
            out.append(self.neurons[i](x))
        return out[0] if len(out)==1 else out
    
    def parameters(self):
        return [p for n in self.neurons for p in n.parameters() ] 
    


class mlp(Module):

    def __init__(self,nin,lnins):
        self.nin=nin
        self.lnins=lnins
        self.sizes=[nin]+lnins
        self.layers=[layer(self.sizes[i],self.sizes[i+1],non_lin=(i != len(self.sizes)-2)) for i in range(len(self.sizes)-1)]
    
    def __call__(self,x):
        for i in range(len(self.lnins)):
            x=self.layers[i](x)
        return x

    def parameters(self):
        return [p for n in self.layers for p in n.parameters() ] 

       
