### Set up this repo:  
- ubuntu 16.01, git, download [TCDTIMITprocessing](www.github.com/matthijsvk/TCDTIMITprocessing).  
- follow instructions there to download, extract and process TCDTIMIT dataset (download ~450GB, processed version ~ 15GB).  
- store all the processed data under a 'TCDTIMIT' directory in your home folder (can be a symlink to another HDD or so). See folder structure shown below.  
- lipreading: faces and mouths are stored in processed/. 
  - lip only: use fileDirOps in lipreading/ to get the needed files from processed, restructure and rename them. Then run databaseToPkl in lipraeding/ to convert to usable .pkl files that can be used for training.  
- audio: extractTCDTIMITaudio.py and/or get TIMIT dataset.    Then datasetToPkl from audioSR/  
- combinedSR: fileDirOps from combinedSR/ to get the images (will be stored in database/). audio from extractTCDTIMITaudio.py. Copy the audio to where the images are stored (merge the folders so the .wav and .phn files are in the same dir as all the gray_120x120_mouth images, stored in a dir per video).   
Folder structure should then be:  
`/home/user/TCDTIMIT / combinedSR / TCDTIMIT / lipspeakers / Lipspkr1 / sa1 / sa1_16_sil.jpg` etc  
(combinedSR or audioSR or lipreading)  


### Installatie Theano/Lasagne op remote GPU server:

Wat ik heb gedaan:

- Ik denk eigenlijk niet dat dit nodig is, aangezien Anaconda zelf ook al een python versie installeert, maar ik zet het er toch even bij:
Python lokaal geïnstalleerd (https://my.justhost.com/cgi/help/python-install).

- Anaconda geïnstalleerd (eerst op mijn pc gedownloaded, en dan via ssh overgezet naar mijn account op leda), daar het bash-bestand uitgevoerd. (https://www.continuum.io/downloads)

- Een Anaconda environment aangemaakt (http://conda.pydata.org/docs/using/using.html). Daar kan je dan eigen software in installeren zonder dat die de rest van het systeem beïnvloedt. Dat installeert ook een python versie, voor  je environment zet je die op 2.7.12. Zie [deze pagina](http://conda.pydata.org/docs/using/envs.html).

- Deze tutorial voor Lasagne/Theano installatie gevolgd: https://github.com/Lasagne/Lasagne/wiki/From-Zero-to-Lasagne-on-Ubuntu-14.04

Het grootste deel van het CUDA-stuk moet je niet doen, omdat CUDA al geïnstalleerd is. GPU boost moet je ook niet doen.
Kijk wel naar het 'configuration' stukje, die 'export' statements zet je in je ~/.bashrc bij.

cuDNN moet je wel nog zelf installeren voor betere performantie. (zie stap 5) Vergeet ook zeker niet je ~/.theanorc aan te passen.

- cuDNN: je moet een account aanmaken op Nvidia Developer (https://developer.nvidia.com/cudnn), dan kan je de library downloaden. Ze zeggen daar dat je ze moet installeren naar /usr/local/, maar je kan het ook lokaal installeren: http://deeplearning.net/software/theano/library/sandbox/cuda/dnn.html (zet die exports bij in je ~/.bashrc)

- Testen:

        - de tests op die installatie- tutorial

        -  http://deeplearning.net/software/theano/tutorial/using_gpu.html#id1 Sla die python code op als bv testGPU.py, en run 'python testGPU.py'.

        - op het eind kan je de MNIST test van het begin van de installatie-tutorial nog eens runnen, dat zou op de GPU moeten werken

### Installatie van Caffe

- follow instructions on their website/github page. Someone made an overview: https://yangcha.github.io/Caffe-Conda/. 
- use gcc5:
```
sudo apt-get install gcc-5 g++-5
sudo ln -s  /usr/bin/gcc-5 /usr/bin/gcc -f
sudo ln -s  /usr/bin/g++-5 /usr/bin/g++ -f
```
- you could get errors like '/usr/lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.20' not found'. Then do this [link](http://askubuntu.com/questions/575505/glibcxx-3-4-20-not-found-how-to-fix-this-error#582910):
```
cd ~/anaconda2/lib
mv -vf libstdc++.so.6 libstdc++.so.6.old
ln -s /usr/lib/x86_64-linux-gnu/libstdc++.so.6 ./libstdc++.so.6
```
- after running 'make runtest' with success, run 'make pycaffe' and 'export PYTHONPATH=/home/user/bin/caffe-master/python' (replace by directory where you installed caffe)
- evt [deze tutorial](https://gist.github.com/SMANKULOV/e3f732a1358dc7dc7458c119d489c4c7) for more instructions

### Other software
- Python IDE: [PyCharm](https://www.jetbrains.com/pycharm/). Installation with Anaconda: see [this link](https://docs.continuum.io/anaconda/ide_integration#pycharm)

Caffe model omzetten in Lasagne model:   
- [Caffe models ResNet](https://onedrive.live.com/?authkey=%21AAFW2-FVoxeVRck&id=4006CBB8476FF777%2117887&cid=4006CBB8476FF777)  
[how to Caffe -> Lasagne](https://github.com/kundan2510/resnet152-pre-trained-imagenet). Version for ResNet50 can be found in the Lasagne/Examples.  
[onderaan deze pagina resnet50.pkl downloaden](https://github.com/Lasagne/Recipes/issues/73)

- for me the iPython notebooks stopped working for some reason, I converted them [(link)](http://stackoverflow.com/questions/17077494/how-do-i-convert-a-ipython-notebook-into-a-python-file-via-commandline#19779226) to normal .py files using
```
jupyter nbconvert --to script [YOUR_NOTEBOOK].ipynb
```


[dlib](http://dlib.net/compile.html), [skikit-image](http://scikit-image.org/docs/dev/install.html)
-> face recognition  
PIL, [ffmpeg](http://ffmpeg.org) -> image pre-processing



### Libraries
Theano: http://www.deeplearning.net/software/theano/  
TensorFlow: https://github.com/tensorflow/tensorflow    
Caffe: http://caffe.berkeleyvision.org/    
Comparison:
https://medium.com/@sentimentron/faceoff-theano-vs-tensorflow-e25648c31800#.js48hkwqm
Lasagne:  https://github.com/Lasagne
no-learn: https://github.com/dnouri/nolearn

Python: 
tqdm, urllib, requests, PIL, pickle, scipy, numpy

Nvidia CUDA:
* installation:  
https://devtalk.nvidia.com/default/topic/938988/cuda-setup-and-installation/-solved-cuda-8-0-on-ubuntu-16-04-gpu-not-available/1  
https://www.jayakumar.org/linux/gtx-1070-on-ubuntu-16-04-with-cuda-8-0-and-theano/  
http://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#package-manager-additional  
* NVIDA page:  
http://www.nvidia.com/object/cuda_home_new.html  
http://developer.nvidia.com
    