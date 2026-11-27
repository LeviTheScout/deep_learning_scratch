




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
    
    def __mult__(self,other):
        a=value(self.val * other.val, _prev=(self,other))
        def back():
            self._grad=other.val*a._grad
            other._grad=self.val*a._grad
        a._back=back
        return a
    
    def backward():
        topo_=[]
        visited=set()
        def topo_graph(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:

            return 



