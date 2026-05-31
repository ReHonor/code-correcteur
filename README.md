# Simulation simple : chaine sans fil urbaine avec fading

Ce projet simule deux liens numeriques :

- canal de controle : code polaire court ;
- canal de donnees : code LDPC simple ;
- modulation BPSK ;
- canal urbain simplifie avec bruit AWGN, fading de Rayleigh, shadowing log-normal et perte de trajet ;
- comparaison du BER selon le SNR.

Le but est pedagogique : le code reste volontairement court et lisible pour un niveau master.

## Installation

```bash
pip install -r requirements.txt
```

## Lancer la simulation

```bash
python simulate.py
```

Le script affiche les BER dans le terminal et sauvegarde la figure dans `results/ber_vs_snr.png`.

## Structure

- `simulate.py` : boucle de simulation et affichage des resultats.
- `wireless_channel.py` : modulation BPSK et canal urbain avec fading.
- `polar_code.py` : encodeur polaire et decodeur SC.
- `ldpc_code.py` : code LDPC simple et decodage belief propagation min-sum.
