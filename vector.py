# main.py

import random
from lll import lll_reduce


# ---- hidden vector (for testing only) ----
SECRET = [7, 3, 11, 5]

def ask(x):
    # this simulates the oracle
    return sum(a*b for a, b in zip(x, SECRET))


# ---- collect queries ----
def collect(n, q):
    X, y = [], []

    for _ in range(q):
        # random query vector
        v = [random.randint(1, 10) for _ in range(n)]
        X.append(v)
        y.append(ask(v))

    return X, y


# ---- build lattice ----
def build_lattice(X, y):
    n = len(X[0])
    m = len(X)

    B = []

    # scaled identity (helps solution stand out)
    for i in range(n):
        row = [0]*(n+m)
        row[i] = 1000
        B.append(row)

    # constraints from dot products
    for i in range(m):
        row = X[i] + [0]*m
        row[n+i] = -y[i]
        B.append(row)

    return B


# ---- recover hidden vector ----
def recover(X, y):
    B = build_lattice(X, y)

    print("[*] running LLL...")

    B_red = lll_reduce(B)

    # scan reduced basis for something that looks like answer
    for row in B_red:
        candidate = row[:len(X[0])]

        # small values → likely correct
        if all(abs(x) < 50 for x in candidate):
            return [round(x) for x in candidate]

    return None


# ---- run ----
if __name__ == "__main__":
    X, y = collect(4, 8)

    result = recover(X, y)

    print("found :", result)
    print("real  :", SECRET)