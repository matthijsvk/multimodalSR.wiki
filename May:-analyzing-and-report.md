# REPORT  

### General 
hyperparameters: LR, activation functions, batch size  
overfitting: train/val/test set, weight regularization, early stopping  

### Audio  
- overview: why?
- nbMFCCs, number of derivatives  
- 61 vs 39 phonemes
- uni vs bidirectional  
- time dependencies (window length?)

- LSTM computation complexity = ? (mem, operations,...). (eg conv -> many ops, little params; FC: many params, little ops) 
  - network depth  -> also link with embedded HW (perf for small networks, low # params). 
  - number of units per layer

-  TIMIT vs TCDTIMIT vs combined. 

 
### Lipreading  
- overview: why? 
- datasets: VidTimit, TCD etc  
- lipreading background & research. why is it hard?  
- different networks, perf vs # params & time  
- speaker dependence; lipspeaker vs volunteers.  
- binary Nets

### Combined 
1. audio outputs vs lipreading outputs vs combined outputs: 
  - error rates. Maybe evaluate with bad noise as inputs for comparison lipreading improvement?  
  - confusion matrices: audio/lip/combined. Link to visemes  
  - binary Nets, reduced precision inference  

2. CNN-LSTM combo for lipreading.  