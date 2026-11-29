
class Module:
    

class neuron(Module):

    def __init__(self,nin):
        self.w=[self.value(np.random.uniform(-1,1),_prev=()) for _ in range(nin)]
        self.b=np.random.uniform(-1,1)

    def __call__(x):
        out=self.b
        for (xi,wi) in zip(x,self.w):
            out+=xi*wi
        return out.tanh()

    def parameters():
        return self.w+[self.b]


class layer:

    def __init__(self,nin,nout):
        self.neurons=[neuron(nin) for _ in range(nout)]

    def __call__(x):
        out=[]
        for i in range(len(self.nin)):
            out.append(self.neurons[i](x))
        
        return out
    
    def parameters():
        return
    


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

    def parameters():
        return
       
