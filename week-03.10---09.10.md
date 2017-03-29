* 8h: installing Theano, CUDA, and dependencies
* 3h: looking for project management software. Redmine, gitLab,... conclusion: GitHub is easiest. work tracking will be done here, with periodic updates to the faculty's hour calculator Excel sheet.
* 5h: setting up wiki, git (first own server, then GitHub)
* 5h: [WildML NN from scratch](https://github.com/matthijsvk/convNets/wiki/links#example-implementations), setup and tutorial

Total: 21


WildML NN from scratch
---------------
* \# layers: guesstimate based on problem
* \# output neurons: from \#output classes
* activity function: tanh, sigmoid, [ReLU](https://en.wikipedia.org/wiki/Rectifier_(neural_networks)). Tanh: derivatie= 1-tanh^2 -> calculate only once, reuse
* output activ. function: [softmax](https://en.wikipedia.org/wiki/Softmax_function) -> probabilities 
![](https://wikimedia.org/api/rest_v1/media/math/render/svg/e348290cf48ddbb6e9a6ef4e39363568b67c09d3) 

![](http://s0.wp.com/latex.php?latex=%5Cbegin%7Baligned%7D++z_1+%26+%3D+xW_1+%2B+b_1+%5C%5C++a_1+%26+%3D+%5Ctanh%28z_1%29+%5C%5C++z_2+%26+%3D+a_1W_2+%2B+b_2+%5C%5C++a_2+%26+%3D+%5Chat%7By%7D+%3D+%5Cmathrm%7Bsoftmax%7D%28z_2%29++%5Cend%7Baligned%7D&bg=ffffff&fg=000&s=0)

* error calculation: [cross-entropy loss](https://en.wikipedia.org/wiki/Cross_entropy#Cross-entropy_error_function_and_logistic_regression)  
![cross-entropy loss](http://s0.wp.com/latex.php?latex=%5Cbegin%7Baligned%7D++L%28y%2C%5Chat%7By%7D%29+%3D+-+%5Cfrac%7B1%7D%7BN%7D+%5Csum_%7Bn+%5Cin+N%7D+%5Csum_%7Bi+%5Cin+C%7D+y_%7Bn%2Ci%7D+%5Clog%5Chat%7By%7D_%7Bn%2Ci%7D++%5Cend%7Baligned%7D++&bg=ffffff&fg=000&s=0)
* finding minimum of error function: [gradient descent](http://cs231n.github.io/optimization-1/)
* finding the gradient vectors (input to gradient descent algorithm): [backpropagation](http://cs231n.github.io/optimization-2/)  
![](http://s0.wp.com/latex.php?latex=%5Cbegin%7Baligned%7D++%26+%5Cdelta_3+%3D+%5Chat%7By%7D+-+y+%5C%5C++%26+%5Cdelta_2+%3D+%281+-+%5Ctanh%5E2+z_1%29+%5Ccirc+%5Cdelta_3W_2%5ET+%5C%5C++%26+%5Cfrac%7B%5Cpartial%7BL%7D%7D%7B%5Cpartial%7BW_2%7D%7D+%3D+a_1%5ET+%5Cdelta_3+%5C%5C++%26+%5Cfrac%7B%5Cpartial%7BL%7D%7D%7B%5Cpartial%7Bb_2%7D%7D+%3D+%5Cdelta_3%5C%5C++%26+%5Cfrac%7B%5Cpartial%7BL%7D%7D%7B%5Cpartial%7BW_1%7D%7D+%3D+x%5ET+%5Cdelta2%5C%5C++%26+%5Cfrac%7B%5Cpartial%7BL%7D%7D%7B%5Cpartial%7Bb_1%7D%7D+%3D+%5Cdelta2+%5C%5C++%5Cend%7Baligned%7D++&bg=ffffff&fg=000&s=0)

---
code:  
* X = coordinates of dots
y = class of dots
* calculate_loss: probs has dimension 200x2 (200 training data, 2 output neurons), C is \# output classes, N is \# training data.
      probs[range(num_examples)] gives the 2 outputs of the net for each the training examples; take the one that should be correct as that is the main source of error (second output should be a lot smaller)
Error in code? -> I think it should be 
`corect_logprobs = -y.dot(np.log(probs[range(num_examples), y])) # -y * log (y_hoedje)`

* in build_model: 
probs = ... -> axis = 1 b/c sum over all training examples; z2 = 200x2
db1 = .... -> axis=0 b/c dim training_size x hiddenLayer_size (200x2)

---
Others: 
* minibatch gradient descent: 


