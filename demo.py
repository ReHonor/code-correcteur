"""
Demo animee : messages traversant le canal urbain avec correction d'erreurs.

Affiche en temps reel chaque trame : bits originaux, bits corrompus,
bits corriges, avec code couleur et statistiques courantes.
"""

import time

import numpy as np

from ldpc_code import LDPCCode
from polar_code import PolarCode
from wireless_channel import bpsk_modulate, urban_fading_channel

RESET  = "\033[0m"
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"

BITS_PER_ROW = 32


def bits_to_str(bits, reference=None):
    """Formate les bits avec couleur selon reference (None = pas de couleur)."""
    out = []
    for i, b in enumerate(bits):
        char = str(int(b))
        if reference is not None:
            if b != reference[i]:
                char = f"{RED}{char}{RESET}"
            else:
                char = f"{DIM}{char}{RESET}"
        out.append(char)
        if (i + 1) % BITS_PER_ROW == 0 and i + 1 < len(bits):
            out.append("\n      ")
    return "".join(out)


def bits_corrected_str(decoded, original):
    """Bits corriges : vert si correct, rouge si erreur residuelle."""
    out = []
    for i, b in enumerate(decoded):
        char = str(int(b))
        if b == original[i]:
            char = f"{GREEN}{char}{RESET}"
        else:
            char = f"{RED}{char}{RESET}"
        out.append(char)
        if (i + 1) % BITS_PER_ROW == 0 and i + 1 < len(decoded):
            out.append("\n      ")
    return "".join(out)


def run_demo(snr_db=6.0, n_frames=30, scheme="ldpc", delay=0.6):
    rng = np.random.default_rng(2026)

    if scheme == "polar":
        code = PolarCode(n=64, k=32)
        label = "Code Polaire (SC)"
    else:
        code = LDPCCode(k=64, parity=32, column_weight=3)
        label = "Code LDPC (BP min-sum)"

    print(f"\n{BOLD}{CYAN}{'='*60}{RESET}")
    print(f"{BOLD}  Simulation canal urbain avec fading — {label}{RESET}")
    print(f"{BOLD}{CYAN}{'='*60}{RESET}")
    print(f"  SNR = {snr_db} dB  |  k = {code.k} bits info  |  n = {code.n} bits codes")
    print(f"  {n_frames} trames\n")
    time.sleep(1.0)

    total_bits = 0
    total_errors_before = 0
    total_errors_after  = 0

    for frame_idx in range(n_frames):
        info       = rng.integers(0, 2, size=code.k, dtype=np.int8)
        coded      = code.encode(info)
        tx         = bpsk_modulate(coded)
        _, llr     = urban_fading_channel(tx, snr_db, rng)
        decoded    = code.decode(llr)

        rx_hard    = (llr < 0.0).astype(np.int8)
        info_rx    = rx_hard[:code.k]

        errors_before = int(np.count_nonzero(info_rx  != info))
        errors_after  = int(np.count_nonzero(decoded   != info))

        total_bits          += code.k
        total_errors_before += errors_before
        total_errors_after  += errors_after

        ber_before = total_errors_before / total_bits
        ber_after  = total_errors_after  / total_bits

        print(f"{BOLD}Trame {frame_idx+1:>3}/{n_frames}{RESET}  "
              f"(BER global avant:{YELLOW}{ber_before:.4f}{RESET}  "
              f"apres:{GREEN}{ber_after:.4f}{RESET})")
        print(f"  {CYAN}Original :{RESET} {bits_to_str(info)}")
        print(f"  {YELLOW}Recu     :{RESET} {bits_to_str(info_rx, reference=info)}")
        print(f"  {GREEN}Corrige  :{RESET} {bits_corrected_str(decoded, info)}")

        if errors_before == 0:
            note = f"{DIM}aucune erreur canal{RESET}"
        elif errors_after == 0:
            note = f"{GREEN}toutes les erreurs corrigees ({errors_before}){RESET}"
        else:
            note = (f"{RED}{errors_after} erreur(s) residuelle(s){RESET} "
                    f"sur {errors_before} en entree")
        print(f"  {note}\n")

        time.sleep(delay)

    print(f"{BOLD}{CYAN}{'='*60}{RESET}")
    print(f"{BOLD}  Resultats finaux{RESET}")
    print(f"{'='*60}")
    print(f"  BER avant correction : {YELLOW}{total_errors_before/total_bits:.5f}{RESET} "
          f"({total_errors_before} erreurs)")
    print(f"  BER apres correction : {GREEN}{total_errors_after/total_bits:.5f}{RESET}  "
          f"({total_errors_after} erreurs)")
    if total_errors_before > 0:
        pct = 100.0 * (1.0 - total_errors_after / total_errors_before)
        print(f"  Taux de correction   : {GREEN}{pct:.1f}%{RESET}")
    print(f"{CYAN}{'='*60}{RESET}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Demo animee de correction d'erreurs")
    parser.add_argument("--snr",    type=float, default=6.0,
                        help="SNR en dB (defaut: 6.0)")
    parser.add_argument("--frames", type=int,   default=30,
                        help="Nombre de trames (defaut: 30)")
    parser.add_argument("--scheme", choices=["ldpc", "polar"], default="ldpc",
                        help="Schema de codage (defaut: ldpc)")
    parser.add_argument("--delay",  type=float, default=0.6,
                        help="Pause entre trames en secondes (defaut: 0.6)")
    args = parser.parse_args()

    run_demo(snr_db=args.snr, n_frames=args.frames,
             scheme=args.scheme, delay=args.delay)
