normally: preprocessing = *mean substraction*
Stanford course: "In the case of images, this corresponds to computing a mean image across the training images and subtracting that mean image from every image to get images where the pixels range from approximately [-127 … 127].
Further common preprocessing is to scale each input feature so that its values range from [-1, 1]."
here, they processed the images using DCT (so between 0 and 1). Still substract mean?  

Maybe first just try, then see  