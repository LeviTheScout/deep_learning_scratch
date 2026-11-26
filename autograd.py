
class value:

    def __init__(self,val, _prev):
        self.val=val
        self._prev=set(_prev)
        self._back=
        self._grad=0
    
    def __repr__(self):
        print(value)

    def __add__(self,other):
        a=value(self.val+other.val, _prev=(self,other))
        return a
    
    def __mult__(self,other):
        a=value(self.val * other.val, _prev=(self,other))
        return a

    



