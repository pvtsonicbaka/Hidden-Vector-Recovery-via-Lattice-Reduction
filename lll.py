# lll.py

# ---- basic vector helpers ----
def dot(u, v):
    return sum(x*y for x, y in zip(u, v))

def scalar_mult(c, v):
    return [c*x for x in v]

def vec_sub(u, v):
    return [x - y for x, y in zip(u, v)]

# ---- Gram-Schmidt ----
# makes vectors orthogonal (removes overlap step by step)
def gram_schmidt(B):
    n = len(B)
    m = len(B[0])

    B_star = [[0]*m for _ in range(n)]
    mu = [[0]*n for _ in range(n)]

    for i in range(n):
        B_star[i] = B[i][:]

        for j in range(i):
            # project current vector onto previous ones
            mu[i][j] = dot(B[i], B_star[j]) / dot(B_star[j], B_star[j])
            proj = scalar_mult(mu[i][j], B_star[j])

            # subtract projection → cleaner direction
            B_star[i] = vec_sub(B_star[i], proj)

    return B_star, mu


# ---- LLL reduction ----
# reduces basis into shorter, nicer vectors
def lll_reduce(B, delta=0.75):
    n = len(B)

    # convert to float (avoids integer division issues)
    B = [list(map(float, row)) for row in B]

    k = 1
    B_star, mu = gram_schmidt(B)

    while k < n:

        # ---- size reduction ----
        for j in range(k-1, -1, -1):
            q = round(mu[k][j])

            if q != 0:
                # shrink current vector using previous ones
                B[k] = vec_sub(B[k], scalar_mult(q, B[j]))

        B_star, mu = gram_schmidt(B)

        # ---- Lovasz condition ----
        lhs = dot(B_star[k], B_star[k])
        rhs = (delta - mu[k][k-1]**2) * dot(B_star[k-1], B_star[k-1])

        if lhs >= rhs:
            # all good, move forward
            k += 1
        else:
            # swap and try again (LLL classic move)
            B[k], B[k-1] = B[k-1], B[k]
            B_star, mu = gram_schmidt(B)
            k = max(k-1, 1)

    return B