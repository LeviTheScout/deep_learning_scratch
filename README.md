

**Deep Learning pathway project**

This git is to track progress and impliment deep learning as i learn to go.

pathways is simple ---
1. watching ander karapathy's playlist. implimnet everything from scratch as it progresses.
2. watch along iit m mitesh khapra playlist for math understanding. 

Main goal is to build everything from scratch using Numpy only. building deep learning archt. as we go.



**Day-2**

- The main idea of how back prop algo works is that we store backward gradient function in the opertions we define. So in addition 
    opertion we define the outputs backward functions which updates its two predecessors gradient. 
- Rather than of weights, the backward functions are define in every *operation* function. So whenever it is called, it 
    automatically updates the gradianets of its predecessors. 
- this upadte in gradient is what we do using, local vs global grad. we multiply gradient because of this operation* global gradient of 
    the output.
- so basically, if i call current.\_back() it will update the gradient of its predecessors.
- in order to get the back prop working, we need to first build a topological graph. this is necessary because, we have to make sure 
    some nodes backward is only ran after its all effecting children, this is possible using topological ordering. start with your final oitput.
- call backward in this topological order that we just got. this way we make sure that we dont call backwards for some node which has dependency
    on node whose backward is not yet called. 
- mkae this a function new backward for each value, in this was we can make grad of any node and before it.
- still could have issue when single value contrbutes in more than one places becuase, gradient could be overwritten. so accumlate them not rewrite.
 :
