import numpy as np

x_train = np.array([0.5, 0.7, 0.9, 1.0, 1.2, 1.4, 1.5, 1.6,
                    1.8, 1.9, 2.1, 2.2, 2.4, 2.6, 2.8, 3.0])
y_train = np.array([0,   0,   0,   0,   0,   0,   0,   0,
                    1,   1,   1,   1,   1,   1,   1,   1])

x_test = np.array([0.8, 1.7, 2.0, 2.9])
y_test = np.array([0, 1, 1, 1])
w=0
b=0
a=0.1
for n in range(1000):
    for i in range(len(x_train)):
        guess= w*x_train[i] +b
        if guess >= 0:
            p = 1
        else:
            p = 0
        error = y_train[i]-p
        slope = (error)*x_train[i]
        w=w+a*(slope)
        b= b+a*(error)*1
for i in range(len(x_test)):
    guess= w*x_test[i] +b
    if guess >= 0:
        p = 1
    else:
        p = 0
    print(p, y_test[i])