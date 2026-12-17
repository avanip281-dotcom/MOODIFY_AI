
"""Extract DEAM-compatible acoustic descriptors using openSMILE."""

import opensmile
import pandas as pd


def extract_features(path, descriptors):
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.ComParE_2016,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors
    )

    frame = smile.process_file(str(path))
    row = frame.mean(axis=0, numeric_only=True)

    values = {}

    for dataset_col, descriptor in descriptors.items():
        descriptor = str(descriptor)

        if descriptor.startswith("pcm_fftMag_mfcc"):
            descriptor = descriptor.replace(
                "pcm_fftMag_mfcc", "mfcc", 1
            )

        if "[" in descriptor:
            base, index = descriptor.split("[", 1)
            smile_name = f"{base}_sma[{index}"
        else:
            smile_name = descriptor + "_sma"

        if smile_name in row.index:
            values[dataset_col] = float(row[smile_name])
        else:
            values[dataset_col] = float("nan")

    return pd.DataFrame([values])
