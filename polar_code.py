import numpy as np


def _polar_transform(bits):
    """Transformee polaire Arikan, en place sur une copie."""
    x = bits.copy()
    n = x.size
    step = 1
    while step < n:
        for start in range(0, n, 2 * step):
            left = slice(start, start + step)
            right = slice(start + step, start + 2 * step)
            x[left] ^= x[right]
        step *= 2
    return x


def _bec_reliability_order(n, erasure_prob=0.5):
    """Construction simple par canal BEC pour classer les positions fiables."""
    z = np.array([erasure_prob], dtype=float)
    while z.size < n:
        upper = 2.0 * z - z**2
        lower = z**2
        z = np.ravel(np.column_stack((upper, lower)))
    return np.argsort(z)


class PolarCode:
    """Petit code polaire systematique pour le canal de controle."""

    def __init__(self, n=64, k=32):
        if n & (n - 1) != 0:
            raise ValueError("n doit etre une puissance de 2")
        if k >= n:
            raise ValueError("k doit etre plus petit que n")
        self.n = n
        self.k = k
        reliable = _bec_reliability_order(n)
        self.info_positions = np.sort(reliable[:k])
        self.frozen = np.ones(n, dtype=bool)
        self.frozen[self.info_positions] = False

    def encode(self, info_bits):
        u = np.zeros(self.n, dtype=np.int8)
        u[self.info_positions] = info_bits.astype(np.int8)
        return _polar_transform(u)

    def decode(self, llr):
        self._u_hat = np.zeros(self.n, dtype=np.int8)
        self._sc_decode_node(llr, offset=0)
        return self._u_hat[self.info_positions]

    def _sc_decode_node(self, llr, offset):
        n = llr.size
        if n == 1:
            if self.frozen[offset]:
                decision = 0
            else:
                decision = 0 if llr[0] >= 0.0 else 1
            self._u_hat[offset] = decision
            return np.array([decision], dtype=np.int8)

        half = n // 2
        left_llr = _f_func(llr[:half], llr[half:])
        u_left = self._sc_decode_node(left_llr, offset)

        right_llr = _g_func(llr[:half], llr[half:], u_left)
        u_right = self._sc_decode_node(right_llr, offset + half)

        return np.concatenate((u_left ^ u_right, u_right)).astype(np.int8)


def _f_func(a, b):
    # Approximation min-sum de la fonction f du decodeur SC.
    return np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))


def _g_func(a, b, u):
    return b + (1.0 - 2.0 * u) * a
