##### CNN + RNN for language identification (not phonemes :()  
from [this example Implementation](https://yerevann.github.io/2016/06/26/combining-cnn-and-rnn-for-spoken-language-identification/), and also (more details) [here](http://yerevann.github.io/2015/10/11/spoken-language-identification-with-deep-convolutional-networks/). They do give some tips on training:  
  -  " Both RNNs and CNNs were trained using adadelta for a few epochs, then by SGD with momentum (0.003 or 0.0003) until overfitting. If SGD with momentum is applied from the very beginning, the convergence is very slow. Adadelta converges faster but usually doesn’t reach high validation accuracy."  
  -  Cropping out frequencies above 5.5KHz helped fight overfitting.
  -  The general architecture of these combinations is a convolutional feature extractor applied on the input, then some recurrent network on top of the CNN’s output, then an optional fully connected layer on RNN’s output and finally a softmax layer.  

##### [TIMIT download](http://academictorrents.com/details/34e2b78745138186976cbc27939b1b34d18bd5b3)  
  - preprocessing: first convert all to lowercase. Run this command _folder depth_ number of times (eg 4 for TIMIT). Run it inside the TIMIT folder( where you find train/, test/ etc...):  
 `find . -depth -print0 | xargs -0 rename '$_ = lc $_'`  
 alternative: `find . -depth -print -execdir rename -f 'y/A-Z/a-z/' '{}' \;`  [source](http://www.commandlinefu.com/commands/view/8165/recursively-change-file-name-from-uppercase-to-lowercase-or-viceversa)    
  lower to upper: `find . -depth -print -execdir rename -f 'y/a-z/A-Z/' '{}' \;`  
  - [convert phonemes](https://github.com/TimovNiedek/timit_tf/blob/master/src/substitute_phones.py) from 61 to 39 in the .phones files, using dictionaries  
  -  create MFCC's: either using HTK and my custom `Preprocessing/prepareWAV_HTK.py` script, or with Python itself:
```
from python_speech_features import mfcc
# read lines with paths of wav files into list 'wavnames'  
for wav in wavnames: 
 inputs = np.asarray([np.random.randn(t, num_features).astype(np.float32) for t in timesteps])

    # Generating random label, the size must be less or equal than timestep in order to achieve the end of the lattice in max timestep
    labels = np.asarray([np.random.randint(0, num_labels, np.random.randint(1, inputs[i].shape[0], (1,))).astype(np.int64) for i, _ in enumerate(timesteps)])

fs, audio = wav.read(audio_filename)
inputs = mfcc(audio, samplerate=fs)
```  
- maybe I can use [this NLTK library](http://www.nltk.org/_modules/nltk/corpus/reader/timit.html) for TIMIT functions? 


##### Recognizing phonemes  
- [the example](https://github.com/YerevaNN/Spoken-language-identification) from last week actually recognizes a language, not phonemes :/. It's useful as source for Lasagne-based LSTM's though.  
- people did do phoneme recognition on TIMIT using Theano, but couldn't find Lasagne implementations. There are some using other libraries:
    -  [here](https://github.com/joergfranke/phoneme_recognition), using Theano and a library called recNet.  
    - Another one: [here](https://github.com/tbornt/phoneme_ctc). This uses TensorFlow.  
    - more TensorFlor: [timit_tf (TiemovNiedek)](https://github.com/TimovNiedek/timit_tf)  
- There's also: [this](https://github.com/KGPML/KGP-ASR): uses CTC cost function in Lasagne. Also preprocess script to generate pkl files from TIMIT dataset. 
- CTC explanation: [blogpost](https://gab41.lab41.org/speech-recognition-you-down-with-ctc-8d3b558943f0#.vxdiclke7).  CTC doesn't require label boundaries; only gives sequence of recognized phonemes. How to use this for my purposes?   
- Both Spoken2Phoneme and Phoneme2Word , implementation in Keras: [here](https://github.com/dtjchen/spoken-command-processor). Very interesting, though only Dense layers, not LSTM -> needs some modification.  
- CTC in Lasagne: https://github.com/justiceamoh/ascii_ctc  

- alignment MFCC- labels: see [this reddit thread](https://www.reddit.com/r/MachineLearning/comments/43j4yf/mfcc_frames_to_phoneme_alignment_in_timit_data/)   


- [PHONEME Recognition in Lasagne on TIMIT](https://github.com/Faur/TIMIT)  


