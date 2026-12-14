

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


**Day-3**
- Instead of divide we can do it as a*(b**-1), so we can impliment x**k where x being constant.
- when we will define some operation which is based on other, here say i do subtraction based on a+(-b), so i dont need to dont need
  to define backward etc. for subtraction, it will inharit it from addition and negation (-1*b) which will inherit from multiplication.
- you need to do .double in order to keep it to double precision(float64) in pytorch, leaf nodes by default required grads in pytorch,
    enforce it using .required\_grad.
- pytorch tensor has .data and .grad attribute. you need to use .item() on it to see values, others it gives a different long answer giving whole tensor and its info.
- pytorch also has similar .backward() function, as we call it on final output
- a neuron class- takes dimension of input as input. and some weight intiated randomly for all input.and constant bias.
- we can define \_\_call\_\_ function on it, through which we can then give actual input to it. n=Neuron(2); n([1,2]).
- after layer of neuron, define a new class for layer. input as number of input neurons and no. of output neurons. then use call function again to pass inputs to it.  
- then make a MLP class. similar way. takes  number of inputs and list of number of neurons in each layer. 
- primary work of whole back prop and gradient is defined in the Value class only. the later classes are because of that, relatively very simple. 


**Day-4**
- gradient descenet on the paramters based on the loss function. 

**Day-5**
- Basically we modify each paramter with some fraction (learning rate) of it's gradient. Gradient descent algorithm.
- flush the gradients to zero in each training loop since our loss gets updated and gradeint is wrt to the loss,
    (not paramters themeselves but their gradietns) otherwise they would keep getting added. 

**Day-6**
- 2ˆ{nd} video. Building makemore, a character level project, to produces name. MLP, RNN, transfromers. 
- started with bigram of the list of names. we count each occurance of two characters. 


**Day-7**
- Broadcasting is necessary and need to be understood. it is operations that mkaes torch or np (i think) divide tensors of diffferent dimesions.
-  we put shape array from right to left, empty ones should be in the left then alligning dims should be either equal or one of them should be 1 , 
    and resulting one will be whichever one is bigger. 0 dim is the edge case.
- If I keepdims=True in some collapse opertion (sum, mean, max etc.) and then if i do Broadcasting, it will be across same axis as that of earlier 
    collapse dimension. 
- this is tricky since it leads to bug and no error message. unless carfult, it would live on in the pipeline.

**Day-8**
- Negative log liklihood as loss function. 
- liklihood is multiplication of all probabilities which would be small so we take log- hence log likelihood. 
    then since we want it as loss, we take negative of it and averge over it, also log of [0,1] would be way negative always. 
    this is also cross entropy loss. 
- One hot encoding - we take intergers of classes which doesnt actully has connection with its interger value and make 0,1 vector where 
    1 is only where the integer value was ..[0,0,0...0,1,0,....,0]


**Day-9,10,11,12**
-  In frequcy table of bigram, we saw that some never occur so it has zero count, which we dont like so we rather have 
    bump start and add K to every count, so most of the empty ones are K and otehrs re K+their count. This makes sures we see the unlikely outcomes too? in soft max of W,
    this leads to each assigning the weight 0 being making it unifrom ? so same idea, so when we do regularisation, we have similar effect as we try to keep the distrbution more unifrom by keeping weights as close to zero as possible, in other activation, this translates to the fact that, we try to keep weights zero so no outlier or any data effect the distrbution agressively.
- L2 regularisation leads to weights getting closer to zero, not exactly zero because the dL/dw terms gets W\_i term, so it peanilzes the big W terms.
- Wherase in L1, the same term doesnt have W\_i but a constant, which no matter what W\_i is, it reduces its value by a constant factor. So big W\_i's gets affected less while
    smaller ones becomes zero. 
- regularisation in general is for not make it get much affected by data and not overfit.
- The softmax-- the usual value we get by x@w is logit values since they span from -inf to +inf since sampled from gaussian, or other dist. then too it has a wide range,
    it cannot be represnting count as in biagram table, so we exponsite it to make it 0 to inf while preserving the relative order. Then we normalize it by dividing by the sum of it, and then it becomes a 
    probability.
    Softmax takes any range values and turn them in [0,1] prob. distrbution.
- we are talking about last output layer over here.


**Day-13**
- We do mini batches of random samples, the idea is that it gives approximate gradients and is faster. 
- It is better to get many small steps along the approximate gradeint direction then fewer along the right one,
    which requires basically to have a lot of samples in one training step.
- In order to find learning rate, basically first check them between a range, choose the approx best one, 
    train with that, once you hit platue in its loss, try decaying the learning rate. 
