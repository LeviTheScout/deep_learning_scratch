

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

**Day-14,15**
- We want weights to be smaller as possible when intialised. otherwise it leads to large loss when in intial output, which is not ideal.
- We would not like a output of a activation to be in its flat/plautue regions at the tail, it would make its gradenit zero and lead to 
    no effect or change. Since there is now way for it to effect the outpu no matter change in input.
    The cause of this is that unscaled W, which leads to large range of linear output, hence when it is squashed, so much mass resides at
    the tails.
- this is mainly problem for activations which has flat tail/s like sigmoid, tanh, relu.Others don't suffer as much on the positive side since they grow linearly, though they can 
    still saturate on the negative tail (or explode on the positive side) when $W$ is unscaled.
- When this happens, neuron never learns, its a dead neuron. 
- in Relu, sometimes they become dead during optimisation. That happens due to high learning-rate and it goes out of data manifold becaue of that
    hence forth no matter what data input we give, it never activates. 
- This happens because relu is zero for all [-inf, 0] so if we push our weights to be highly negative enough due to high learning rate, it would always show up negative and hence 
    lead to zero always. its gradient will also be zero locally so recovery is also hard. it could only happen if we have extreme outlier data point/s which could make it positve.
    this doenst happen with other activations because, not all of them have output and the graident both being zero at those times. so they are easy to recover.
- esentially throgh each layer, we want to preserve the variance of the data. beacause of unsacled W, after linear and activation, it explodes.
- kaiming init - intialise weights with std. being factor of 1/root(number of input aka features). this cancels out the acces varaince that is introduced by the weights.
    the factor is multiplied by 'gain' based on the activation, so that becomes our std. deviation.
- Batch Normalisation- normalise hidden states (x@w+b) , which is what we want them to be. 
- BatchNorm is a stronger way to prevent exploding or vanishing activations throughout training. Since multiplying by $W$ changes the variance (while adding $b$ only shifts the 
    mean and doesn't affect variance), BatchNorm explicitly normalizes the layer's output across the batch to mean $0$ and variance $1$, and then uses two learnable parameters 
    $\gamma$ and $\beta$ to let the network choose the optimal scale and shift for each neuron.
- as name says, it is done across batch/samples for each feature. Layer normalisation is done across dimensions.
- post training, for inference we will still need those normailising mean and std. It is calualtated online while training. 
-With BatchNorm or LayerNorm, you no longer have to agonize over exact activation-specific gain factors (5/3 vs sqrt(2)), but you should still use standard random zero-mean 
    initialization (np.random.randn(nin, nout) / np.sqrt(nin) or 0.02) so gradients stay proportional to weight magnitudes, symmetry is broken, and $\sigma^2 \gg \epsilon$. 
- when you do batch normaisation, you dont need bias additionally, since it subtracted out anyway. the beta paramter takes care of it. 
- so basic structre is multiplication with w layer  --- > batch normalisation ---> non-lineararity , repeat. 
- this beta and gamma are per input dimension parameters per layer. i.e. each input of layer has one, across all layers wherever introduced. 

**Day-16**
-  If we stack only the linear layers then yes expressivity is only equivalent to one linear layer. 
    But the chain rule and optimsation will not collapse like that. Each weight will have effective move based on the other weigths, it 
    esentially learns low-rank and high pattern things. This is beacuse of chain rule and optimisation of instead of one layer W_eff we have W1xW2...

**Day-17**
- BatchNorm stablises the deep networks. 
- video - " Building makemore Part 3: Activations & Gradients, BatchNorm " has graphs which works as diagnostics of network, refer them again if needed.
*Backpropogation*
- [Andraw's blog](https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b)

**Day-18**
- in cross-entropy, we basically select all the probablity of the next sequence (I am talking about last layer), so NN output array of all 27 characs, we select
    only 1 for each sample (being the correct next word), we do that for our whole batch , averge it over those samples. 
- So essentially the graident depents only on those 1 weight per character of that final prob verctor of each sample. which is also 1/n , n being the batch size. 
 since loss is -(a+b+c)/3 -- grad wrt each a,b,c -- > -1/3
- we take log in our cross entropy before this, so when gradietn comes from this averge steps to log, it becomes 1/prob * (incoming grad),
    here, incoming grad will be 1 only for the next charc, if prob closer to 1, it wont change much, but if prob <<1, then gradient will taht charavters probablity's 
    gradient higher.
- we need to explicitly handle un-broadcasting of the broadcasted operands in binary operations. we do that by summing across the replicated dimension.
    which is sum across all samples- same as we know, if we one entity is being used two different places, its gradient will be added from those both paths.
    since we are using multiple samples in one - go, this 1 entity which works on all of them individuall same, its gradient gets added.
- when operation is addtion, it simply acts as router- which is it lets derivate pass through all involed operads equally, the same it got. since its dervative is 1.
- We need to broadcast in backprop when we do aggerate such as sum() or mean(). as we showed sum would have just derivate 1 so whatrerver we got from flow of backprop,
    brodcast it to match the dimnesion directly.
- de-broadcasting in binary operations, and broadcasting in aggreagate -- in backprop, reverse of what we have in forward. 
- for softmax we subtract the maximums in the numerator for stabilitty (check). since prob. dont change by subtracting one value from all, so its fine.
    due to exp() if we dont do it, it could lead to large numbers because of exp and hence overflow.
- since it is somoething that doesnt change anything numberically, we observe that their gradients are very very small. 
    which is soemthing we expect becuase it is not supposed to effect any terms moving forward, and hence not effecting the final loss--zero (very very small grad numerically).
- for maximum operation from a row/column, we need index of that particular max/min value, since gradient will only come from that, so basically local grad would be all
    zeros except that index being 1, and multiplied by global derivative. Similar to probability thing that we did in the first step of loss.
    Also boradcasting here again, since similar to mean,sum, this maximum/min is also a aggreagate function.
-   Binary op: forward broadcasts implicitly → backward must un-broadcast (sum). NumPy won't do that for you, so you wrote it.
    Aggregate: forward reduces explicitly → backward must broadcast. NumPy already does that, so you only had to restore the deleted axis.

**Day-19**
- need to be carful with matrix derivaties. The dimension matching usually helps, since that would tell which transpose and order of multiplications.
    One thing to keep in mind is that dimension of deriavtive of matrix should same as that of matrix, so take transpose and order of multiplication of global and local matrix that way. 
- Bessel's correction - in varaince/std computation we divide by n-1 instead of n. 
    Why? - by n it leads to biased estimate of var while n-1 leads to unbiased varaince. [Check] sample variance with dividing n leads to underestimate the variance of population hence biased, n-1 being unbiased.

**Day-20**
- Some of the dervative expressions such as cross-entropy has simpler derivative combined, then breaking it in binary operations is expensive. 
    - it is P_i (where i!=y, so grad of all other probs in softmax output) for label being y, and for right label prob p_y it is p_y-1, so consider it logit derivative this way. 

**day-21**
- Batchnorm's training and infeence modes needs to be changed, this could leads to bugs.
- Use of torch.tensor(tonsor_name).view(new_shape) is very useful, try to use it when required. 
