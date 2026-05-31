import numpy as np
from ldpc_code import LDPCCode
from wireless_channel import bpsk_modulate, urban_fading_channel


def test_ldpc_simulation():
    rng = np.random.default_rng(2026)
    code = LDPCCode(k=64, parity=32, column_weight=3)
    snr_db = 6.0
    n_frames = 30

    errors_before = 0
    errors_after = 0
    total_bits = 0

    for _ in range(n_frames):
        info = rng.integers(0, 2, size=code.k, dtype=np.int8)
        coded = code.encode(info)
        tx = bpsk_modulate(coded)
        _, llr = urban_fading_channel(tx, snr_db, rng)
        decoded = code.decode(llr)

        rx_hard = (llr < 0.0).astype(np.int8)
        errors_before += int(np.count_nonzero(rx_hard[:code.k] != info))
        errors_after += int(np.count_nonzero(decoded != info))
        total_bits += code.k

    ber_before = errors_before / total_bits
    ber_after = errors_after / total_bits

    assert errors_before > 0, "Aucune erreur canal generee — SNR trop eleve"
    assert ber_after < ber_before, "Le decodeur n'ameliore pas le BER"
