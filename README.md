# Handwritten Digit Recognition

Classifies handwritten digits (0-9) with neural networks built in TensorFlow/Keras, comparing three architectures.

## Dataset
[MNIST](https://keras.io/api/datasets/mnist/): 60,000 training and 10,000 test images, each 28x28 grayscale. Keras downloads it on first use.

## Models
| Model | Hidden layers | Epochs |
|---|---|---|
| 1 | none | 5 |
| 2 | 100 | 5 |
| 3 | 200, 100 | 10 |

The notebook uses a sigmoid output layer. `train.py` uses softmax, the standard choice when picking one of several classes.

## Usage
```bash
pip install -r requirements.txt
jupyter notebook HandWrittenDigitRecognition.ipynb
python train.py              # compare the models and save the best one
python predict.py digit.png  # recognise your own digit
```

## Limitations
`predict.py` expects one clear digit on a plain background. Accuracy on photos is usually lower than on MNIST.
