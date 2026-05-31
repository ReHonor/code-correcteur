from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ldpc_code import LDPCCode
from polar_code import PolarCode
from wireless_channel import bpsk_modulate, urban_fading_channel


def simulate_scheme(code, snr_db_values, n_frames, rng, label):
    ber_values = []

    for snr_db in snr_db_values:
        bit_errors = 0
        total_bits = 0

        for _ in range(n_frames):
            info = rng.integers(0, 2, size=code.k, dtype=np.int8)
            coded = code.encode(info)
            tx = bpsk_modulate(coded)
            _, llr = urban_fading_channel(tx, snr_db, rng)
            decoded = code.decode(llr)

            bit_errors += np.count_nonzero(decoded != info)
            total_bits += info.size

        ber = bit_errors / total_bits
        ber_values.append(ber)
        print(f"{label:8s} | SNR = {snr_db:>4.1f} dB | BER = {ber:.5f}")

    return np.array(ber_values)


def main():
    rng = np.random.default_rng(2026)
    snr_db_values = np.arange(0, 13, 2)
    n_frames = 120

    polar = PolarCode(n=64, k=32)
    ldpc = LDPCCode(k=64, parity=32, column_weight=3)

    print("Simulation d'une chaine sans fil urbaine avec fading")
    print(f"Trames par point SNR : {n_frames}\n")

    ber_polar = simulate_scheme(polar, snr_db_values, n_frames, rng, "Polar")
    print()
    ber_ldpc = simulate_scheme(ldpc, snr_db_values, n_frames, rng, "LDPC")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.semilogy(snr_db_values, ber_polar, "o-", label="Controle : code polaire")
    plt.semilogy(snr_db_values, ber_ldpc, "s-", label="Donnees : code LDPC")
    plt.grid(True, which="both", linestyle="--", linewidth=0.6)
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("BER selon le SNR - canal urbain avec fading")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "ber_vs_snr.png", dpi=160)
    print(f"\nFigure sauvegardee : {results_dir / 'ber_vs_snr.png'}")


if __name__ == "__main__":
    main()
