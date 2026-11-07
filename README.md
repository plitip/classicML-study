# classicML-study

My code from learning machine learning from scratch. I'm a first-year engineering student working through Cornell's CS4780 and Stanford's CS229 (Andrew Ng), and I write each algorithm myself in NumPy before using any library version of it.

## What's here

**knn_fromscratch.py**
k-nearest neighbors on a tiny made-up dataset (8 training points, 4 test points). My first try at the algorithm: measure distance to every point, take the k closest, majority vote.

**handwriting_recognition.py**
The same kNN, used to read handwritten digits (0–9). Picks k on a validation set, then checks it once on the test set. It also tests on a second digits file, `optdigits.tra`, which you can download from the [UCI repository](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).

**breastcancer_detection.py**
kNN on sklearn's breast cancer dataset (569 patients, 30 measurements each). Best k was 3, with 8.8% test error. I also counted which kind of mistakes it made: 4 missed cancers and 6 false alarms. Same score, very different costs.

**spamfilter.py**
Multinomial Naive Bayes spam filter for text messages, from scratch: bag of words, word counts per class, add-one (Laplace) smoothing, and log probabilities so long messages don't underflow. Data: the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (5,574 messages, 13% spam), 80/20 stratified split. Test results: precision 0.88, recall 0.93 (10 missed spam, 19 false alarms). Put `SMSSpamCollection` in the same folder before running.

**micrograd.ipynb** and **micrograd_fromscratch.py**
Code-along with Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) video (Neural Networks: Zero to Hero): a tiny autograd engine that builds a computation graph and runs backprop through it. The `.py` file is an earlier, unfinished version.

## Running it

You need Python with NumPy and scikit-learn:

```
pip install numpy scikit-learn
python breastcancer_detection.py
```

sklearn is only used to load the datasets and split them. The models are my own code.
