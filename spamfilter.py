import numpy as np
from sklearn.model_selection import train_test_split

messages = []
labels = []
f = open("SMSSpamCollection", encoding="utf-8")
for line in f:
    label, text = line.strip().split("\t", 1)
    messages.append(text)
    labels.append(1 if label == "spam" else 0)
f.close()

x_train, x_test, y_train, y_test = train_test_split(
    messages, labels, test_size=0.2, random_state=0, stratify=labels
)

def cleanup(string):
    kept = []
    for ch in string:
        if ch.isalnum() or ch == " ":
            kept.append(ch.lower())
    return "".join(kept).split()

clean_train = [cleanup(m) for m in x_train]
clean_test = [cleanup(m) for m in x_test]

spam_counts = {}
ham_counts = {}
for words, label in zip(clean_train, y_train):
    for word in words:
        if label == 1:
            spam_counts[word] = spam_counts.get(word, 0) + 1
        else:
            ham_counts[word] = ham_counts.get(word, 0) + 1

p_spam = sum(y_train) / len(y_train)
p_ham = 1 - p_spam
total_spam = sum(spam_counts.values())
total_ham = sum(ham_counts.values())
vocab_size = len(set(spam_counts) | set(ham_counts))

print("p_spam:", p_spam)
print("'free' in spam vs ham:", spam_counts.get("free", 0), ham_counts.get("free", 0))

def predict(words):
    spam_score = np.log(p_spam)
    ham_score = np.log(p_ham)
    for word in words:
        p_ws = (spam_counts.get(word, 0) + 1) / (total_spam + vocab_size)
        p_wh = (ham_counts.get(word, 0) + 1) / (total_ham + vocab_size)
        spam_score += np.log(p_ws)
        ham_score += np.log(p_wh)
    return 1 if spam_score > ham_score else 0

preds = np.array([predict(words) for words in clean_test])
truth = np.array(y_test)

tp = np.sum((preds == 1) & (truth == 1))
fp = np.sum((preds == 1) & (truth == 0))
fn = np.sum((preds == 0) & (truth == 1))

print("precision:", tp / (tp + fp))
print("recall:   ", tp / (tp + fn))
print("missed spam:", fn, " false alarms:", fp)

mine = [
    "Congratulations you won a free prize, claim now!!!!",
    "are we still on for lunch tomorrow?",
]
for m in mine:
    print(predict(cleanup(m)), m)