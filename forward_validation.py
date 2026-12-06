"""Evaluate candidate spectra with the companion FNN and CIEDE2000."""

from functools import lru_cache

import numpy as np
import torch
from torch import nn


GEOMETRY = ("r_nm", "p_nm", "topAg_nm", "AAO_nm", "botAg_nm")
SPECTRUM = tuple(f"T_{wavelength}" for wavelength in range(400, 701))
LAB = ("L", "a", "b")
RESPONSE_COLUMNS = {"spectrum": SPECTRUM, "lab": LAB}
D65_WHITE_POINT_XYZ = (95.047, 100.0, 108.883)


class ForwardValidator:
    def __init__(self, path, response, device, trust_legacy):
        checkpoint = torch.load(path, map_location="cpu", weights_only=not trust_legacy)
        self.device = device
        self.response = response
        columns = RESPONSE_COLUMNS[response]
        if checkpoint.get("format") == "aao-fnn-v1":
            if (
                checkpoint["geometry_columns"] != list(GEOMETRY)
                or checkpoint["target"] != response
                or checkpoint["target_columns"] != list(columns)
            ):
                raise ValueError(f"Expected an FNN checkpoint with the {response} output schema.")
            self.x_mean = checkpoint["input_mean"].numpy()
            self.x_scale = checkpoint["input_scale"].numpy()
            self.y_mean = checkpoint["output_mean"].numpy()
            self.y_scale = checkpoint["output_scale"].numpy()
            widths = checkpoint.get("hidden_sizes", [64, 128, 128, 128])
            activation = checkpoint.get("activation", "relu")
        elif trust_legacy and {"model_state", "scaler_X", "scaler_Y"} <= checkpoint.keys():
            self.x_mean, self.x_scale = checkpoint["scaler_X"].mean_, checkpoint["scaler_X"].scale_
            self.y_mean, self.y_scale = checkpoint["scaler_Y"].mean_, checkpoint["scaler_Y"].scale_
            widths, activation = [64, 128, 128, 128], "relu"
            if len(self.y_mean) != len(columns):
                raise ValueError(f"The legacy FNN does not predict {response} values.")
        else:
            raise ValueError("Expected a companion FNN checkpoint.")

        layers = []
        width = len(GEOMETRY)
        layer_type = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU}[activation]
        for hidden_width in widths:
            layers.extend((nn.Linear(width, hidden_width), layer_type()))
            width = hidden_width
        layers.append(nn.Linear(width, len(columns)))
        self.model = nn.Sequential(*layers).to(device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    @torch.inference_mode()
    def compare(self, target, geometry, batch_size):
        from colour import delta_E

        normalized = torch.as_tensor((geometry - self.x_mean) / self.x_scale, dtype=torch.float32)
        predictions = torch.cat([self.model(batch.to(self.device)).cpu() for batch in normalized.split(batch_size)])
        predictions = predictions.numpy() * self.y_scale + self.y_mean
        if self.response == "spectrum":
            target_lab = spectrum_to_lab(target)
            predicted_lab = spectrum_to_lab(predictions)
        else:
            target_lab, predicted_lab = target, predictions
        scores = [target_lab, predicted_lab, delta_E(target_lab, predicted_lab, method="CIE 2000")]
        if self.response == "spectrum":
            scores.append(np.sqrt(np.mean((target - predictions) ** 2, axis=1)))
        return np.column_stack(scores)


def spectrum_to_lab(spectra):
    """Integrate 400–700 nm transmittance under D65 with the CIE 1931 2° observer."""
    from colour import XYZ_to_Lab, XYZ_to_xy

    xyz = np.clip(spectra, 0, 1) @ d65_weights()
    return XYZ_to_Lab(xyz, illuminant=XYZ_to_xy(D65_WHITE_POINT_XYZ))


@lru_cache(maxsize=1)
def d65_weights():
    from colour import MSDS_CMFS, SDS_ILLUMINANTS, SpectralShape

    shape = SpectralShape(400, 700, 1)
    observer = MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(shape)
    illuminant = SDS_ILLUMINANTS["D65"].copy().align(shape)
    weights = observer.values * illuminant.values[:, None]
    return weights / weights[:, 1].sum()
