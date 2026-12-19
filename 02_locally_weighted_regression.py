import numpy as np

x_train = np.array([0.40, 0.61, 0.83, 1.04, 1.26, 1.47, 1.69, 1.90,
                    2.11, 2.33, 2.54, 2.76, 2.97, 3.19, 3.40])
y_train = np.array([174, 169, 248, 272, 306, 337, 341, 385,
                    399, 469, 450, 461, 477, 488, 498])

x_test = np.array([0.7, 1.6, 2.5, 3.2])
y_test = np.array([218, 355, 444, 497])


a=0.1
τ=0.1
for x in range(len(x_test)):
    w=0
    b=0
    for o in range(1000):
        for i in range(len(x_train)):
            
            k = np.exp((-(x_train[i] - x_test[x])**2 / (2*τ**2) ))
            guess= w*x_train[i] +b
            error = y_train[i]-guess
            slope = (error)*x_train[i]
            w=w+a*k*(slope)
            b= b+a*k*(error)*1
    guess= w*x_test[x] +b
    print(guess, y_test[x])

# the loops messed me up a ton i need to revise the order and how to get it from intuition alone.