- [half functional Lasagne TIMIT](https://github.com/Faur/TIMIT/)  
- [tensorflow SR: Wavenet](https://github.com/buriburisuri/speech-to-text-wavenet)  -> example how to use sequence length?  
- [inputs with variable length input sequence](https://groups.google.com/forum/#!topic/lasagne-users/os0j3f_Th5Q) 
- [audio input to LSTM: format](http://stackoverflow.com/questions/34661818/building-speech-dataset-for-lstm-binary-classification?noredirect=1&lq=1)   
- lots of stuff improved on last week's work (preprocessing etc) -> see there for explanations  

### Connecting Data and network structure
- wrong input shape?  not all input files same size (some WAV longer than others) -> when stored in numpy array, data.shape = (4512,) instead of (4512,300,26)  
   - need to add a Sequence_length to each input?  
   - need to pad with zeros and add mask somehow? How to train properly?  
-> see [http://colinraffel.com/talks/hammer2015recurrent.pdf](http://colinraffel.com/talks/hammer2015recurrent.pdf). [CODE](https://github.com/craffel/Lasagne-tutorial/blob/master/examples/recurrent.py)  
-> [Lasagne basics](http://colinraffel.com/talks/next2015lasagne.pdf)  

- You can get the output shape of a Lasagne layer by calling `print(l_dense.output_shape)`  

### Combining Audio and Image  
- [Multiple inputs to Lasagne](https://groups.google.com/forum/#!topic/lasagne-users/oJ2LxJyFJK0)   
- [Multiple networks combined](https://groups.google.com/forum/#!topic/lasagne-users/P_OakWeHwj0)  