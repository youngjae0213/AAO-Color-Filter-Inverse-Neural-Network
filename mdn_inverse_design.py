"""Generate candidate AAO color-filter structures for a target spectrum or Lab color."""

import argparse
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from forward_validation import GEOMETRY, LAB, RESPONSE_COLUMNS, ForwardValidator
from mdn_model import MDNModel, negative_log_likelihood, representative, sample_candidates


PROFILES = {
    "midas": ((64, 128, 128, 128, 128, 128), 10, 2.5),
    "baseline": ((64, 128, 128), 15, 1.0),
}


def read_table(path):
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError("Use a .csv or .xlsx input file.")


def values(frame, columns):
    missing = [column for column in columns if column not in frame]
    if missing:
        raise ValueError(f"Missing {len(missing)} required column(s): {', '.join(missing[:6])}")
    array = frame.loc[:, list(columns)].to_numpy(dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("The required columns must contain finite numeric values and at least one row.")
    return array


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32)


def run_epoch(model, batches, temperature, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    with torch.set_grad_enabled(training):
        for inputs, targets in batches:
            inputs, targets = inputs.to(device), targets.to(device)
            loss = negative_log_likelihood(targets, *model(inputs, temperature))
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(inputs)
    return loss_sum / len(batches.dataset)


def train(args, device):
    frame = read_table(args.data)
    columns = RESPONSE_COLUMNS[args.input]
    response, geometry = values(frame, columns), values(frame, GEOMETRY)
    if len(frame) < 3:
        raise ValueError("Training requires at least three rows for the train, validation and test splits.")

    validator = make_validator(args, args.input, device)
    torch.manual_seed(args.seed)
    order = np.random.default_rng(args.seed).permutation(len(frame))
    heldout_size = max(1, int(0.15 * len(order)))
    validation, test, training = np.split(order, [heldout_size, 2 * heldout_size])
    x_scaler = StandardScaler().fit(response[training])
    y_scaler = MinMaxScaler().fit(geometry[training])
    x_norm, y_norm = x_scaler.transform(response), y_scaler.transform(geometry)
    train_batches = DataLoader(
        TensorDataset(tensor(x_norm[training]), tensor(y_norm[training])),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_batches = DataLoader(
        TensorDataset(tensor(x_norm[validation]), tensor(y_norm[validation])),
        batch_size=args.batch_size,
    )
    hidden_sizes, default_mixtures, start_temperature = PROFILES[args.profile]
    mixtures = default_mixtures if args.mixtures is None else args.mixtures
    model = MDNModel(len(columns), len(GEOMETRY), mixtures, hidden_sizes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=20)
    checkpoint = {
        "format": "aao-mdn-v1",
        "input": args.input,
        "input_columns": list(columns),
        "geometry_columns": list(GEOMETRY),
        "hidden_sizes": list(hidden_sizes),
        "mixtures": mixtures,
        "x_scaler_mean": torch.from_numpy(x_scaler.mean_),
        "x_scaler_scale": torch.from_numpy(x_scaler.scale_),
        "y_scaler_min": torch.from_numpy(y_scaler.min_),
        "y_scaler_scale": torch.from_numpy(y_scaler.scale_),
        "constant_geometry": torch.from_numpy(y_scaler.data_range_ == 0),
        "geometry_min": torch.from_numpy(y_scaler.data_min_),
    }
    history = []
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        remaining = (args.epochs - epoch) / max(1, args.epochs - 1)
        temperature = 1 + (start_temperature - 1) * remaining
        train_nll = run_epoch(model, train_batches, temperature, device, optimizer)
        val_nll = run_epoch(model, val_batches, 1.0, device)
        if not np.isfinite([train_nll, val_nll]).all():
            raise ValueError(f"Training produced a non-finite loss at epoch {epoch}.")
        scheduler.step(val_nll)
        history.append((epoch, train_nll, val_nll, temperature))
        if val_nll < best_val:
            best_val = val_nll
            checkpoint["model"] = {key: weight.detach().cpu().clone() for key, weight in model.state_dict().items()}
        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:4d} | train NLL {train_nll:.5f} | validation NLL {val_nll:.5f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output_dir / f"mdn_{args.input}.pt")
    pd.DataFrame(history, columns=["epoch", "train_nll", "val_nll", "temperature"]).to_csv(
        args.output_dir / "history.csv", index=False
    )
    model.load_state_dict(checkpoint["model"])
    predicted = decode(model, checkpoint, x_norm[test], 0, 0.0, args.batch_size, device)[:, 0, :]
    results = pd.DataFrame(geometry[test], columns=[f"actual_{name}" for name in GEOMETRY])
    results = results.join(pd.DataFrame(predicted, columns=GEOMETRY))
    results.insert(0, "source_row", test + 1)
    add_validation(results, response[test], validator, args.batch_size)
    summarize_color(results)
    write_results(results, args.output_dir / "test_predictions.xlsx")
    print(f"Held-out geometry RMSE: {np.sqrt(np.mean((predicted - geometry[test]) ** 2)):.5f} nm")
    print(f"Results saved to {args.output_dir}")


@torch.inference_mode()
def decode(model, checkpoint, normalized_inputs, samples, minimum_sigma, batch_size, device):
    model.eval()
    predictions = []
    for batch in tensor(normalized_inputs).split(batch_size):
        mean, scale, log_weight = model(batch.to(device))
        mapped = representative(mean, log_weight).unsqueeze(0)
        if samples:
            draws = sample_candidates(mean, scale, log_weight, samples, minimum_sigma)
            mapped = torch.cat((mapped, draws))
        predictions.append(mapped.transpose(0, 1).cpu().numpy())

    output = (np.concatenate(predictions) - np.asarray(checkpoint["y_scaler_min"])) / np.asarray(
        checkpoint["y_scaler_scale"]
    )
    if "constant_geometry" in checkpoint:
        constant = np.asarray(checkpoint["constant_geometry"])
        output[..., constant] = np.asarray(checkpoint["geometry_min"])[constant]
    return output


def load_model(path, device, trust_legacy):
    checkpoint = torch.load(path, map_location="cpu", weights_only=not trust_legacy)
    if checkpoint.get("format") == "aao-mdn-v1":
        response = checkpoint["input"]
        if (
            checkpoint["geometry_columns"] != list(GEOMETRY)
            or checkpoint["input_columns"] != list(RESPONSE_COLUMNS[response])
        ):
            raise ValueError("The checkpoint columns do not match the supported geometry or response schema.")
        hidden_sizes = checkpoint["hidden_sizes"]
        mixtures = checkpoint["mixtures"]
    elif trust_legacy and {"model", "x_scaler_mean", "x_scaler_scale", "y_scaler_min", "y_scaler_scale"} <= checkpoint.keys():
        try:
            response = {3: "lab", 301: "spectrum"}[len(checkpoint["x_scaler_mean"])]
        except KeyError as exc:
            raise ValueError("The legacy MDN expects neither Lab values nor a 301-point spectrum.") from exc
        state = checkpoint["model"]
        hidden_sizes = [weight.shape[0] for key, weight in state.items()
                        if key.startswith("backbone.net.") and key.endswith(".weight")]
        mixtures = state["mdn.out.weight"].shape[0] // (len(GEOMETRY) * 3)
    else:
        raise ValueError("Expected an AAO MDN checkpoint.")
    model = MDNModel(len(RESPONSE_COLUMNS[response]), len(GEOMETRY), mixtures, hidden_sizes).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint, response


def make_validator(args, response, device):
    if args.forward_checkpoint:
        return ForwardValidator(args.forward_checkpoint, response, device, args.trust_legacy_checkpoint)
    return None


def add_validation(results, targets, validator, batch_size):
    passes = (2 * results["r_nm"] <= results["p_nm"]) & (results[list(GEOMETRY)] > 0).all(axis=1)
    results["passes_geometry_check"] = passes
    if validator is None:
        return
    geometry = results.loc[passes, list(GEOMETRY)].to_numpy()
    scores = [f"{prefix}_{c}" for prefix in ("target", "predicted") for c in LAB] + ["delta_e_2000"]
    if validator.response == "spectrum":
        scores.append("spectrum_rmse")
    results[scores] = np.nan
    if len(geometry):
        results.loc[passes, scores] = validator.compare(targets[passes], geometry, batch_size)


def summarize_color(results):
    if "delta_e_2000" not in results:
        return
    difference = results["delta_e_2000"].dropna()
    if len(difference):
        print(f"FNN color validation | scored {len(difference)} of {len(results)} candidates | "
              f"mean ΔE2000 {difference.mean():.4f} | ΔE2000 ≤ 2: {(difference <= 2).mean():.1%}")
    else:
        print("No candidate passed the geometry check for FNN color validation.")


def write_results(results, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        results.to_csv(path, index=False)
    else:
        results.to_excel(path, index=False, engine="openpyxl")


def predict(args, device):
    model, checkpoint, response = load_model(args.checkpoint, device, args.trust_legacy_checkpoint)
    validator = make_validator(args, response, device)
    targets = values(read_table(args.data), RESPONSE_COLUMNS[response])
    count = args.samples + 1
    torch.manual_seed(args.seed)

    def candidate_batches():
        for start in range(0, len(targets), args.batch_size):
            target = targets[start:start + args.batch_size]
            normalized = (target - np.asarray(checkpoint["x_scaler_mean"])) / np.asarray(checkpoint["x_scaler_scale"])
            geometry = decode(model, checkpoint, normalized, args.samples, args.minimum_sigma, args.batch_size, device)
            batch = pd.DataFrame(geometry.reshape(-1, len(GEOMETRY)), columns=GEOMETRY)
            batch.insert(0, "candidate", np.tile(np.arange(count), len(target)))
            batch.insert(0, "target_row", np.repeat(np.arange(start + 1, start + 1 + len(target)), count))
            add_validation(batch, np.repeat(target, count, axis=0) if validator else None, validator, args.batch_size)
            return_order = ["target_row", "candidate"]
            if validator:
                return_order.insert(1, "delta_e_2000")
            yield batch.sort_values(return_order)

    total = len(targets) * count
    if args.output.suffix.lower() == ".xlsx":
        if total >= 1_048_576:
            raise ValueError("The candidate count exceeds the XLSX row limit. Use a CSV output.")
        write_results(pd.concat(candidate_batches(), ignore_index=True), args.output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=args.output.parent, suffix=".csv", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            with temporary_path.open("w", encoding="utf-8", newline="") as stream:
                for index, batch in enumerate(candidate_batches()):
                    batch.to_csv(stream, header=index == 0, index=False)
            temporary_path.replace(args.output)
        finally:
            temporary_path.unlink(missing_ok=True)
    print(f"Saved {total} candidates to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train an MDN and evaluate its representative prediction")
    train_parser.add_argument("--input", choices=RESPONSE_COLUMNS, default="spectrum")
    train_parser.add_argument("--profile", choices=PROFILES, default="midas")
    train_parser.add_argument("--mixtures", type=int)
    train_parser.add_argument("--epochs", type=int, default=2000)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--output-dir", type=Path, default=Path("outputs/mdn"))

    predict_parser = commands.add_parser("predict", help="Generate and optionally score geometry candidates")
    predict_parser.add_argument("--checkpoint", type=Path, required=True)
    predict_parser.add_argument("--samples", type=int, default=0, help="Random draws per target in addition to candidate 0")
    predict_parser.add_argument("--minimum-sigma", type=float, default=0.0, help="Sampling floor in normalized geometry units")
    predict_parser.add_argument("--output", type=Path, required=True)

    for command in (train_parser, predict_parser):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--batch-size", type=int, default=16)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.add_argument("--forward-checkpoint", type=Path, help="Companion FNN checkpoint for color validation")
        command.add_argument("--trust-legacy-checkpoint", action="store_true",
                             help="Allow loading legacy pickle checkpoints from trusted sources")

    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.command == "train":
        if args.epochs < 1 or not 0 < args.learning_rate < float("inf") or (args.mixtures is not None and args.mixtures < 1):
            parser.error("--epochs, --learning-rate and --mixtures must be positive and finite")
    else:
        if args.samples < 0 or not 0 <= args.minimum_sigma < float("inf"):
            parser.error("--samples and --minimum-sigma must be finite and non-negative")
        if args.output.suffix.lower() not in {".csv", ".xlsx"}:
            parser.error("--output must end in .csv or .xlsx")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or auto.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    try:
        {"train": train, "predict": predict}[args.command](args, device)
    except (OSError, ValueError, RuntimeError, pickle.UnpicklingError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
