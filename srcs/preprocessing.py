import mne
import numpy as np
import os
import glob
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle

class EEGLoader:
    def __init__(self, data_path="../data"):
        self.data_path = data_path
        self.freq_bands = {'mu': (8, 12), 'beta': (13, 30)}
        self.channel_names = None  # sera rempli après le premier epoch

    def load_selected_eeg_files(self, runs_to_keep, nb_file):
        """Charge les fichiers EEG pour les runs spécifiés."""
        mains = ["R03", "R07", "R11"]
        main_imaginaire = ["R04", "R08", "R12"]
        mains_pieds = ["R05", "R09", "R13"]
        mains_pieds_imaginaire = ["R06", "R10", "R14"]

        if runs_to_keep == "mains":
            runs_to_keep = mains
        elif runs_to_keep == "main_imaginaire":
            runs_to_keep = main_imaginaire
        elif runs_to_keep == "mains_pieds":
            runs_to_keep = mains_pieds
        elif runs_to_keep == "mains_pieds_imaginaire":
            runs_to_keep = mains_pieds_imaginaire

        selected_files = []
        for subject in range(1, nb_file + 1):
            subject_folder = f"S{subject:03d}"
            subject_path = os.path.join(self.data_path, subject_folder)
            if not os.path.exists(subject_path):
                continue
            for run in runs_to_keep:
                pattern = os.path.join(subject_path, f"*{run}.edf")
                files = glob.glob(pattern)
                selected_files.extend(files)
        return selected_files

    def load_data(self, selected_files):
        """Charge les fichiers EEG et renvoie une liste d'objets Raw avec barre de progression."""
        all_raws = []
        print(f"Chargement de {len(selected_files)} fichiers EEG...")
        for filepath in tqdm(selected_files, desc="Chargement fichiers EEG"):
            raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
            all_raws.append(raw)
        return all_raws

    def apply_basic_filtering(self, raw):
        """Applique un filtrage passe-bande et un filtre notch."""
        raw_filter = raw.copy()
        raw_filter.filter(l_freq=8, h_freq=30, verbose=False)
        raw_filter.notch_filter(freqs=50, verbose=False)
        return raw_filter

    def split_into_epochs(self, raw):
        """Découpe le signal en epochs autour des événements T1 et T2."""
        events, event_id = mne.events_from_annotations(raw, verbose=False)
        selected_event_id = {'T1': event_id['T1'], 'T2': event_id['T2']}
        epochs = mne.Epochs(
            raw,
            events,
            event_id=selected_event_id,
            tmin=-1.0,
            tmax=4.0,
            baseline=(-1.0, 0.0),
            preload=True,
            verbose=False
        )
        return epochs

    def extract_spectral_features(self, epochs_list):
        """Transforme les epochs en features spectrales (puissance par bande et canal)."""
        X_list = []
        y_list = []

        for epochs in epochs_list:
            data = epochs.get_data()  # (n_epochs, n_channels, n_times)
            labels = epochs.events[:, -1]  # 1=T1, 2=T2
            n_epochs, n_channels, n_times = data.shape
            features = np.zeros((n_epochs, n_channels * len(self.freq_bands)))
            sfreq = epochs.info['sfreq']

            for epoch_idx in range(n_epochs):
                feature_idx = 0
                for ch_idx in range(n_channels):
                    signal_data = data[epoch_idx, ch_idx, :]
                    freqs, psd = signal.welch(signal_data, fs=sfreq, nperseg=min(256, len(signal_data)))
                    for band_name, (f_low, f_high) in self.freq_bands.items():
                        band_mask = (freqs >= f_low) & (freqs <= f_high)
                        band_power = np.mean(psd[band_mask])
                        features[epoch_idx, feature_idx] = band_power
                        feature_idx += 1

            X_list.append(features)
            y_list.append(labels)

        X_features = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)

        # Récupérer les noms des canaux
        if self.channel_names is None:
            self.channel_names = epochs.info['ch_names']

        return X_features, y

    def preprocess(self, all_raws):
        """Applique le filtrage, découpe en epochs et extrait les features spectrales avec barre."""
        epochs_list = []
        print("Prétraitement des données EEG...")
        for raw in tqdm(all_raws, desc="Prétraitement EEG"):
            raw_filter = self.apply_basic_filtering(raw)
            epochs = self.split_into_epochs(raw_filter)
            epochs_list.append(epochs)

        X, y = self.extract_spectral_features(epochs_list)

        # Créer le DataFrame pandas
        columns = []
        for ch in self.channel_names:
            for band in self.freq_bands.keys():
                columns.append(f'{ch}_{band}')
        df = pd.DataFrame(X, columns=columns)
        df['label'] = y

        return df

    def load_and_preprocess(self, runs_to_keep, nb_file):
        """Méthode tout-en-un : charge les fichiers et renvoie le DataFrame."""
        selected_files = self.load_selected_eeg_files(runs_to_keep, nb_file)
        all_raws = self.load_data(selected_files)
        df = self.preprocess(all_raws)
        return df
def main():  
    # Prétraitement une seule fois
    loader = EEGLoader(data_path="../data")
    df = loader.load_and_preprocess(runs_to_keep="mains_pieds", nb_file=109)

    # Sauvegarde du DataFrame
    with open("df_mains_pieds_reels.pkl", "wb") as f:
        pickle.dump(df, f)

if __name__ == "__main__":
    main()