#### database management  
- goal: converting .Wav files to .MFCC files using HTK toolbox;
       - if you have MFCC file of whole .wav, extract specific parts from it using   
`HCopy -C config0 -s 10e7 -e 11e7 source.mfcc target.mfcc`  (cuts 00:10 .. 00:11 from source.)  
- do this in batch using scripts, see `audioSR/Preprocessing`   
 
    1. find a database (eg [using this](https://github.com/15101538237ren/TIMIT_Crawler))  
    1. search folders for .wav files; save them in a file; prepare file (.scp) for HCopy batch command. See `prepareWAV_HTK.py`  
    2. the WAV files had corrupted headers; fix them -> see `fixWavs.py`  
    3. run prepareWAV_HTK on fixed Wavs  
    4. run HCopy using the output wrom prepareWAV_HTK
    5. copy files in 'mfc' folder back to wav folder. All label files, wav files, and mfc files are now together.  

- Using the data: 
    - [HTK data format](http://www.ee.columbia.edu/ln/labrosa/doc/HTKBook21/node58.html)   

##### Visualizing Audio
- [visualizing audio signals](https://sites.google.com/site/haskell102/home/frequency-analysis-of-audio-file-with-python-numpy-scipy).  
   Slightly modified version in `audioSR/Preprocessing/helpFunctions/wavToPng.py`  
- MFC visualization: see visualizeMFC.m  (using [this Matlab library](https://nl.mathworks.com/matlabcentral/fileexchange/32849-htk-mfcc-matlab))  


##### Audio SR plan  
- prepare Audio SR: find example implementations (can't find much for Lasagne? Maybe work with Keras/TF/Torch or so, and then somehow combine both models? Or write everything from scratch?)  
-  important resources:  
    - [LAS](https://arxiv.org/abs/1508.01211): MFCCs -> series of chars.  
    - [CNN SR from raw audio](http://ronan.collobert.com/pub/matos/2015_cnnspeech_interspeech.pdf). Quite interesting, they use CNN directly, don't generate MFCC using HTK.  
    - Hrayr example implementation: [Blogpost](https://yerevann.github.io/2016/06/26/combining-cnn-and-rnn-for-spoken-language-identification/) and [GitHub repo](https://github.com/YerevaNN/Spoken-language-identification/tree/master/theano). Could possibly use this.  
    - [Python implementation, bidirectional LSTM with TIMIT preprocessing](https://github.com/tbornt/phoneme_ctc)  

##### TODO  
finishing lipreading software so we can easily choose a different network/model to use when evaluating.
  Also add [Top-1 and Top-5 accuracy](https://github.com/Lasagne/Lasagne/issues/504)
- look at Microsoft paper (VGG, ResNet for speech): https://arxiv.org/abs/1610.05256