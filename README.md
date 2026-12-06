# Handwritten Digit Recognition with a Small CNN

Trained a small convolutional neural network on MNIST and compared it with a simple fully connected baseline (MLP). Tracked loss and accuracy per epoch, tested the effect of learning rate and data augmentation, and analysed errors with a confusion matrix and misclassified digits.

**Tech:** Python, PyTorch, scikit-learn, matplotlib

## Project structure

```
src/
  data.py          load MNIST, 55k train / 5k val / 10k test, optional augmentation
  models.py        BaselineMLP and SmallCNN
  train.py         training loop, per-epoch logging to history.json
  plot_curves.py   loss and accuracy curves for all runs
  evaluate.py      test accuracy, confusion matrix, misclassified digits
  summary.py       table of all runs
outputs/           saved models, histories, plots
```

## How to run

```
pip install -r requirements.txt
python src/train.py --model mlp
python src/train.py --model cnn
python src/train.py --model cnn --lr 0.01
python src/train.py --model cnn --augment
python src/plot_curves.py
python src/evaluate.py --run cnn_lr0.001_aug
python src/summary.py
```

## Results

| Model | LR | Augmentation | Params | Best val acc |
|---|---|---|---|---|
| MLP baseline | 0.001 | no | 109,386 | 97.34% |
| CNN | 0.001 | no | 105,866 | 98.76% |
| CNN | 0.01 | no | 105,866 | 97.28% |
| CNN | 0.001 | yes | 105,866 | 99.06% |

Final test accuracy of the best model (CNN, lr 0.001, augmentation): **99.03%**.

## Findings

- The CNN beats the MLP by about 1.4 points with slightly fewer parameters.
- A learning rate of 0.01 was too high: the CNN fell to 97.28%, below the MLP.
- Augmentation (small shifts and rotations) gave about +0.3 points. This is a single run per setting, so the gain is small and not statistically tested.
- Most errors are visually similar pairs, mainly 9 mistaken for 4 or 8, and 7 mistaken for 2. Many misclassified digits are ambiguous even to a human.

## Possible improvements

Run several random seeds per setting, try a learning-rate sweep (0.0003 to 0.003), and add batch normalisation.


data/
__pycache__/