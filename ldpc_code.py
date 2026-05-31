import numpy as np


class LDPCCode:
    """Code LDPC pedagogique avec matrice H = [P^T | I]."""

    def __init__(self, k=96, parity=48, column_weight=3, seed=7):
        self.k = k
        self.parity = parity
        self.n = k + parity
        rng = np.random.default_rng(seed)

        p_matrix = np.zeros((k, parity), dtype=np.int8)
        for row in range(k):
            cols = rng.choice(parity, size=column_weight, replace=False)
            p_matrix[row, cols] = 1

        self.p_matrix = p_matrix
        self.h = np.hstack((p_matrix.T, np.eye(parity, dtype=np.int8)))
        self.check_to_var = [np.flatnonzero(self.h[m]) for m in range(parity)]
        self.var_to_check = [np.flatnonzero(self.h[:, v]) for v in range(self.n)]

    def encode(self, info_bits):
        info = info_bits.astype(np.int8)
        parity_bits = (info @ self.p_matrix) % 2
        return np.concatenate((info, parity_bits)).astype(np.int8)

    def decode(self, llr, max_iter=15):
        """Decodeur belief propagation min-sum en domaine LLR."""
        m_checks, n_vars = self.h.shape
        q = np.zeros((m_checks, n_vars), dtype=float)
        r = np.zeros((m_checks, n_vars), dtype=float)

        for v in range(n_vars):
            q[self.var_to_check[v], v] = llr[v]

        hard = (llr < 0.0).astype(np.int8)
        for _ in range(max_iter):
            syndrome = (self.h @ hard) % 2
            if not syndrome.any():
                break

            for m, vars_m in enumerate(self.check_to_var):
                values = q[m, vars_m]
                signs = np.prod(np.sign(values + 1e-12))
                abs_values = np.abs(values)
                min1_index = np.argmin(abs_values)
                min1 = abs_values[min1_index]
                min2 = np.partition(abs_values, 1)[1] if abs_values.size > 1 else min1

                for local_i, v in enumerate(vars_m):
                    magnitude = min2 if local_i == min1_index else min1
                    r[m, v] = signs * np.sign(values[local_i] + 1e-12) * magnitude

            posterior = llr.copy()
            for v in range(n_vars):
                posterior[v] += np.sum(r[self.var_to_check[v], v])
                q[self.var_to_check[v], v] = posterior[v] - r[self.var_to_check[v], v]

            hard = (posterior < 0.0).astype(np.int8)

        return hard[: self.k]
