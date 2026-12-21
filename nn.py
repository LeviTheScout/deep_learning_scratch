import numpy as np
from autograd import value

class Module:

    def zero_grad(self):
        for p in self.parameters():
            p._grad=np.zeros_like(p.val)

    def parameters(self):
        return []
    


class Layer(Module):

    def __init__(self,nin,nout,non_lin=True):
        self.nin=nin
        self.nout=nout
        self.non_lin=non_lin
        self.W=value(np.random.normal(0,1,size=(self.nin,self.nout)))
        self.b=value(np.random.normal(0,1,size=(1,nout)))


    def __call__(self,X):
        out=X @ self.W + self.b
        return out.tanh() if self.non_lin else out 
    
    def parameters(self):
        return [self.W, self.b] 
    
class BatchNorm1d(Module):

    def __init__(self,nin,eps=1e-5,momentum=0.1):
        self.nin=nin
        self.eps=eps
        self.momentum=momentum
        self.training=True 
        self.gamma=value(np.ones((1,nin)))
        self.beta=value(np.zeros((1,nin)))
        self.mean_online=np.zeros((1,nin))
        self.var_online=np.ones((1,nin))

    def __call__(self,X):
        assert isinstance(X,value)
        if self.training:
            batch_mean=X.mean(axis=0,keepdims=True)
            batch_var=((X-batch_mean)**2).mean(axis=0,keepdims=True)
        
            self.mean_online=(1-self.momentum)*self.mean_online + self.momentum * batch_mean.val
            self.var_online=(1-self.momentum)*self.var_online + self.momentum * batch_var.val
            
        else:
            batch_mean=self.mean_online
            batch_var=self.var_online
        out=self.gamma*((X-batch_mean)/(batch_var+self.eps)**0.5)+self.beta
        return out
    
    def parameters(self):
        return [self.gamma, self.beta]

class mlp(Module):

    def __init__(self,nin,lnins):
        self.nin=nin
        self.lnins=lnins
        self.sizes=[nin]+lnins
        self.layers=[Layer(self.sizes[i],self.sizes[i+1],non_lin=(i != len(self.sizes)-2)) for i in range(len(self.sizes)-1)]
    
    def __call__(self,x):
        for i in range(len(self.lnins)):
            x=self.layers[i](x)
        return x

    def parameters(self):
        return [p for n in self.layers for p in n.parameters() ] 

       
