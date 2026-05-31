import numpy as np


def bpsk_modulate(bits):
    """0 -> +1, 1 -> -1."""
    return 1.0 - 2.0 * bits


def bpsk_demodulate(symbols):
    return (symbols < 0.0).astype(np.int8)


def urban_fading_channel(tx_symbols, snr_db, rng, distance_m=500.0):
    """Canal urbain simplifie : path loss, shadowing, Rayleigh et AWGN.

    Le recepteur connait le gain instantane et egalise le signal. C'est une
    hypothese classique pour etudier le codage sans melanger l'estimation canal.
    """
    snr_linear = 10.0 ** (snr_db / 10.0)

    # Modele log-distance : perte de trajet plus forte en milieu urbain.
    path_loss_exp = 3.5
    path_gain = (1.0 / distance_m) ** (path_loss_exp / 2.0)

    # Shadowing log-normal lent, exprime comme gain d'amplitude.
    shadowing_db = rng.normal(loc=0.0, scale=4.0)
    shadowing_gain = 10.0 ** (-shadowing_db / 20.0)

    # Fading rapide de Rayleigh par symbole.
    rayleigh_gain = rng.rayleigh(scale=1.0 / np.sqrt(2.0), size=tx_symbols.size)
    channel_gain = path_gain * shadowing_gain * rayleigh_gain

    rx_clean = channel_gain * tx_symbols
    signal_power = np.mean(rx_clean**2)
    noise_power = signal_power / snr_linear
    noise = rng.normal(0.0, np.sqrt(noise_power), size=tx_symbols.size)
    rx = rx_clean + noise

    # Egalisation coherente. Le petit epsilon evite une division instable.
    equalized = rx / (channel_gain + 1e-12)
    equalized_noise_var = noise_power / ((channel_gain + 1e-12) ** 2)
    llr = 2.0 * equalized / (equalized_noise_var + 1e-12)

    return equalized, llr
