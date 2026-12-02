import argparse
import os
import warnings

import librosa
import noisereduce as nr
import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter

SUPPORTED_EXTENSIONS = (".wav", ".mp3", ".ogg", ".flac")


def butter_bandpass(lowcut: float, highcut: float, fs: int, order: int = 4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return b, a


def bandpass_filter(data: np.ndarray, lowcut: float, highcut: float, fs: int, order: int = 4) -> np.ndarray:
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return lfilter(b, a, data)


def preprocess_audio(
    y: np.ndarray,
    sr: int,
    use_denoise: bool = True,
    use_bandpass: bool = True,
    lowcut: float = 300.0,
    highcut: float = 3400.0,
    pre_emphasis: float = 0.97,
    top_db: float = 30.0,
) -> np.ndarray:
    """
    Preprocessing pipeline for speech emotion recognition:
    1. Optional stationary noise reduction
    2. Optional band-pass filter (default 300-3400 Hz)
    3. Pre-emphasis filter
    4. Silence trimming
    5. Peak amplitude normalization
    """
    processed = np.asarray(y, dtype=np.float32)

    if processed.size == 0:
        return processed

    if use_denoise:
        try:
            processed = nr.reduce_noise(y=processed, sr=sr, stationary=True)
        except Exception as e:
            print(f"Peringatan: Noise reduction gagal ({e}). Melanjutkan tanpa noise reduction.")

    if use_bandpass:
        try:
            processed = bandpass_filter(processed, lowcut=lowcut, highcut=highcut, fs=sr, order=4)
        except Exception as e:
            print(f"Peringatan: Band-pass filter gagal ({e}). Melanjutkan tanpa band-pass filter.")

    if pre_emphasis > 0 and processed.size > 1:
        processed = np.append(processed[0], processed[1:] - pre_emphasis * processed[:-1])

    processed, _ = librosa.effects.trim(processed, top_db=top_db)

    peak = np.max(np.abs(processed)) if processed.size > 0 else 0.0
    if peak > 0:
        processed = processed / peak

    return processed


def extract_features_emotion(
    file_path: str,
    max_duration: float = 30.0,
    min_samples: int = 1024,
    n_mfcc: int = 13,
    use_denoise: bool = True,
    use_bandpass: bool = True,
) -> dict | None:
    """Extract spectral, prosodic (f0, rms, zcr), and MFCC summary features from an audio file."""
    try:
        y, sr = librosa.load(file_path, mono=True, duration=max_duration)
        y_processed = preprocess_audio(
            y,
            sr,
            use_denoise=use_denoise,
            use_bandpass=use_bandpass,
        )

        if len(y_processed) < min_samples:
            print(f"Peringatan: Melewatkan '{file_path}' karena audio terlalu pendek setelah preprocessing.")
            return None

        spec_cent = librosa.feature.spectral_centroid(y=y_processed, sr=sr)
        spec_bw = librosa.feature.spectral_bandwidth(y=y_processed, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=y_processed, sr=sr)
        zcr = librosa.feature.zero_crossing_rate(y_processed)
        rms = librosa.feature.rms(y=y_processed)[0]

        f0, voiced_flag, _ = librosa.pyin(
            y_processed,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
        )
        voiced_f0 = f0[voiced_flag] if f0 is not None and voiced_flag is not None else np.array([])

        mfccs = librosa.feature.mfcc(y=y_processed, sr=sr, n_mfcc=n_mfcc)

        features = {
            "filename": os.path.basename(file_path),
            "spectral_centroid_mean": float(np.mean(spec_cent)),
            "spectral_centroid_std": float(np.std(spec_cent)),
            "spectral_bandwidth_mean": float(np.mean(spec_bw)),
            "spectral_bandwidth_std": float(np.std(spec_bw)),
            "rolloff_mean": float(np.mean(rolloff)),
            "rolloff_std": float(np.std(rolloff)),
            "zcr_mean": float(np.mean(zcr)),
            "zcr_std": float(np.std(zcr)),
            "rms_mean": float(np.mean(rms)),
            "rms_std": float(np.std(rms)),
            "f0_mean": float(np.mean(voiced_f0)) if voiced_f0.size > 0 else 0.0,
            "f0_std": float(np.std(voiced_f0)) if voiced_f0.size > 0 else 0.0,
        }

        for i, mfcc in enumerate(mfccs):
            features[f"mfcc{i + 1}_mean"] = float(np.mean(mfcc))
            features[f"mfcc{i + 1}_std"] = float(np.std(mfcc))

        return features

    except Exception as e:
        print(f"Error memproses file '{file_path}': {e}")
        return None


def collect_audio_files(dataset_dir: str) -> list[tuple[str, str]]:
    """
    Collect (file_path, label) pairs for audio files organized inside emotion subfolders
    (e.g., dataset_dir/<emotion>/<file>.wav).
    """
    samples: list[tuple[str, str]] = []

    if not os.path.isdir(dataset_dir):
        return samples

    for root, _, files in os.walk(dataset_dir):
        # Skip files directly at the dataset root since they have no emotion subfolder
        if os.path.abspath(root) == os.path.abspath(dataset_dir):
            continue

        label = os.path.basename(root)
        for filename in sorted(files):
            if filename.lower().endswith(SUPPORTED_EXTENSIONS):
                samples.append((os.path.join(root, filename), label))

    return samples


def run_pipeline(
    dataset_dir: str,
    output_csv: str,
    use_denoise: bool = True,
    use_bandpass: bool = True,
) -> pd.DataFrame:
    samples = collect_audio_files(dataset_dir)

    if not samples:
        print(f"Peringatan: Tidak ada file audio di subfolder dalam '{dataset_dir}'.")
        return pd.DataFrame()

    print(f"Ditemukan {len(samples)} file audio. Memulai ekstraksi fitur emosi...")

    all_features = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)

        for idx, (file_path, label) in enumerate(samples, start=1):
            if idx % 50 == 0 or idx == len(samples):
                print(f"Memproses file ke-{idx}/{len(samples)}: {file_path}")

            data = extract_features_emotion(
                file_path,
                use_denoise=use_denoise,
                use_bandpass=use_bandpass,
            )
            if data is not None:
                data["label"] = label
                all_features.append(data)

    if not all_features:
        print("Tidak ada fitur yang berhasil diekstrak.")
        return pd.DataFrame()

    df = pd.DataFrame(all_features)
    front_cols = ["filename", "label"]
    ordered_cols = front_cols + [c for c in df.columns if c not in front_cols]
    df = df[ordered_cols]

    output_parent = os.path.dirname(os.path.abspath(output_csv))
    if output_parent:
        os.makedirs(output_parent, exist_ok=True)

    df.to_csv(output_csv, index=False)
    print(f"\nEkstraksi fitur selesai.")
    print(f"Total file berhasil diproses: {len(df)}")
    print(f"Fitur disimpan ke: {output_csv}")
    return df


def parse_args():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_dataset = os.path.join(base_dir, "organized_ravdess_data")
    default_output = os.path.join(base_dir, "emotion_audio_features.csv")

    parser = argparse.ArgumentParser(description="Preprocess audio and extract emotion features.")
    parser.add_argument(
        "--dataset-dir",
        default=default_dataset,
        help="Path to folder containing emotion subfolders (default: ./organized_ravdess_data)",
    )
    parser.add_argument(
        "--output",
        default=default_output,
        help="Path to output CSV file (default: ./emotion_audio_features.csv)",
    )
    parser.add_argument(
        "--no-denoise",
        action="store_true",
        help="Disable stationary noise reduction",
    )
    parser.add_argument(
        "--no-bandpass",
        action="store_true",
        help="Disable 300-3400 Hz band-pass filter",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        dataset_dir=args.dataset_dir,
        output_csv=args.output,
        use_denoise=not args.no_denoise,
        use_bandpass=not args.no_bandpass,
    )