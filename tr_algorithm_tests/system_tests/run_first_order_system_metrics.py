from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import h5py
import numpy as np
import pandas as pd
import scipy.io as scio
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "26"
RESULT_DIR = DATA_PATH / "0719_noise_calibration_102_all20"
RUNS_CSV = RESULT_DIR / "first_order_system_metrics_runs.csv"
DEFAULT_CALIBRATION_ID = 102

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qosst_bob.parameters_estimation.base import DefaultEstimator
from qosst_core.modulation.gaussian import GaussianModulation
from qosst_core.modulation.qam import QAMModulation
from qosst_core.schema.detection import SINGLE_POLARISATION_RF_HETERODYNE

from excess_noise_policy import asymptotic_point_skr


HV = 1.2821e-19
DSP_DATA_VARIANCE = 4
DATA_MODULATION_SIZE = 4
DATA_MODULATION_CLS = GaussianModulation(DSP_DATA_VARIANCE)
DATA_NUM_SYMBOLS = 32 * 7
ITERATIONS = 512 * 20
TRAIN_VARIANCE = DSP_DATA_VARIANCE * 100
TRAIN_MODULATION_SIZE = 4
TRAIN_MODULATION_CLS = QAMModulation(TRAIN_VARIANCE, TRAIN_MODULATION_SIZE)
TRAIN_NUM_SYMBOLS = 32

SYMBOL_RATE = 0.5e9
ROLL_OFF = 0.3
C_SYMBOL_RATE = 0.1e9
C_VARIANCE = 0 * DSP_DATA_VARIANCE
C_FREQUENCIES = 0.6e9
C_MODULATION_CLS = QAMModulation(C_VARIANCE, TRAIN_MODULATION_SIZE)
C_ROLL_OFF = 0.2
FREQUENCY_SHIFT = 1e9

ZC_LENGTH = 3989
ZC_ROOT = 5
ZC_RATE = 0.1e9
DAC_RATE = 5e9
ADC_RATE = 5e9

QTONE_FILTERING_CUTOFF = SYMBOL_RATE * (1 + ROLL_OFF)
PTONE_FILTERING_CUTOFF = 200e3
CTONE_FILTERING_CUTOFF = C_SYMBOL_RATE * (1 + C_ROLL_OFF)
PROCESS_SUBFRAMES = False
SUBFRAME_LENGTH = 100
FIR_SIZE = 500
EXCL = None
PILOT_PHASE_FILTERING_SIZE = 0
SCHEMA = SINGLE_POLARISATION_RF_HETERODYNE
DEBUG = False

DEFAULT_FILE_IDS = list(range(201, 221))
DEFAULT_ALGORITHMS = ["godard", "gardner_fixed"]
AVAILABLE_ALGORITHMS = ["godard", "gardner", "gardner_fixed"]
DEFAULT_OFFSET_UI = [0.0]
SPS = DAC_RATE / SYMBOL_RATE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run first-order timing-recovery system-level metrics without "
            "modifying the original receiver code."
        )
    )
    parser.add_argument(
        "--file-ids",
        type=int,
        nargs="+",
        default=DEFAULT_FILE_IDS,
        help="Capture IDs to process, for example: --file-ids 201 202 203",
    )
    parser.add_argument(
        "--algorithms",
        choices=AVAILABLE_ALGORITHMS,
        nargs="+",
        default=DEFAULT_ALGORITHMS,
        help="Receiver variants to run.",
    )
    parser.add_argument(
        "--offset-ui",
        type=float,
        nargs="+",
        default=DEFAULT_OFFSET_UI,
        help=(
            "Optional injected waveform timing offsets in UI. The default 0 "
            "runs the unmodified captures."
        ),
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=RESULT_DIR,
        help="Output directory for CSV files.",
    )
    parser.add_argument(
        "--calibration-id",
        type=int,
        default=DEFAULT_CALIBRATION_ID,
        help="Matched electronic/shot-noise calibration ID (default: 102).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rerun rows that already exist in the output CSV.",
    )
    return parser.parse_args()


def load_rxdsp_variant(algorithm: str):
    variant_path = (
        Path(__file__).resolve().parent
        / "rxdsp_variants"
        / f"rxdsp_overlapFFT_{algorithm}_system.py"
    )
    if not variant_path.exists():
        raise FileNotFoundError(f"Missing receiver variant: {variant_path}")

    module_name = f"qosst_bob.dsp.rxdsp_overlapFFT_{algorithm}_system_eval"
    spec = importlib.util.spec_from_file_location(module_name, variant_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load receiver variant: {variant_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_h5_channel_2(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        group = handle["/Waveforms/Channel 2"]
        values = np.asarray(group["Channel 2Data"][:], dtype=np.float64)
        values *= float(group.attrs["YInc"])
        values += float(group.attrs["YOrg"])
    return values


def load_shared_data(calibration_id: int | None = DEFAULT_CALIBRATION_ID) -> dict:
    sequence_i = np.loadtxt(DATA_PATH / "I_Xdata.txt")
    sequence_q = np.loadtxt(DATA_PATH / "I_Ydata.txt")
    sequence_x = sequence_i + 1j * sequence_q

    train_sequence = loadmat(DATA_PATH / "train.mat")["train"][0][:, 0]
    dsp_symbols = scio.loadmat(DATA_PATH / "symbol.mat")["symbol"][0][:, 0]

    sps = int(DAC_RATE / SYMBOL_RATE)
    p_sequence_quantum = np.sum(np.abs(dsp_symbols) ** 2) / sps / len(dsp_symbols)
    p_sequence = np.sum(np.abs(sequence_x) ** 2) / sps / (len(sequence_x) / sps)
    p_out = 2.92e-9 * p_sequence_quantum / p_sequence
    alice_photon_number = p_out / (HV * SYMBOL_RATE)

    shared = {
        "sequence_x": sequence_x,
        "train_sequence": train_sequence,
        "dsp_symbols": dsp_symbols,
        "alice_photon_number": alice_photon_number,
        "calibration_id": calibration_id,
    }
    if calibration_id is not None:
        electronic_path = DATA_PATH / f"spne{calibration_id}.h5"
        total_path = DATA_PATH / f"spnt{calibration_id}.h5"
        if not electronic_path.exists() or not total_path.exists():
            raise FileNotFoundError(
                f"Missing calibration pair: {electronic_path.name}, "
                f"{total_path.name}"
            )
        shared["elec_raw"] = load_h5_channel_2(electronic_path)
        shared["shot_raw"] = load_h5_channel_2(total_path)
    return shared


def load_capture(file_id: int) -> tuple[np.ndarray, np.ndarray]:
    ch1 = DATA_PATH / f"sp{file_id:03d}_ch1.mat"
    ch2 = DATA_PATH / f"sp{file_id:03d}_ch2.mat"
    if not ch1.exists() or not ch2.exists():
        raise FileNotFoundError(f"Missing capture pair: {ch1.name}, {ch2.name}")
    data = scio.loadmat(ch1)["channel1_volts"][0]
    pilot = scio.loadmat(ch2)["channel2_volts"][0]
    return data, pilot


def shift_waveform(values: np.ndarray, offset_samples: float) -> np.ndarray:
    if abs(offset_samples) < 1e-12:
        return values
    x = np.arange(len(values), dtype=float)
    shifted_x = x - offset_samples
    real = np.interp(shifted_x, x, np.real(values), left=np.real(values[0]), right=np.real(values[-1]))
    if np.iscomplexobj(values):
        imag = np.interp(
            shifted_x,
            x,
            np.imag(values),
            left=np.imag(values[0]),
            right=np.imag(values[-1]),
        )
        return real + 1j * imag
    return real


def completed_keys(rows: pd.DataFrame) -> set[tuple[str, int, float, int]]:
    if rows.empty:
        return set()
    ok_rows = rows[rows.get("dsp_success", False).astype(bool)]
    return {
        (
            str(row.algorithm),
            int(row.file_id),
            round(float(row.injected_offset_ui), 9),
            int(getattr(row, "calibration_id", -1)),
        )
        for row in ok_rows.itertuples(index=False)
    }


def append_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if not csv_path.exists():
        new_row.to_csv(csv_path, index=False)
        return

    existing_columns = list(pd.read_csv(csv_path, nrows=0).columns)
    if existing_columns == list(new_row.columns):
        new_row.to_csv(csv_path, mode="a", header=False, index=False)
        return

    existing = pd.read_csv(csv_path)
    merged = pd.concat([existing, new_row], ignore_index=True, sort=False)
    temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    merged.to_csv(temporary, index=False)
    temporary.replace(csv_path)


def algorithm_overhead_fraction(algorithm: str) -> float:
    # For this comparison the training sequence is treated as part of the
    # existing frame structure, not as an extra overhead charged to Gardner.
    return 0.0


def run_one(
    *,
    rxdsp,
    algorithm: str,
    file_id: int,
    offset_ui: float,
    shared: dict,
) -> dict:
    data, pilot = load_capture(file_id)
    offset_samples = float(offset_ui) * float(SPS)
    if abs(offset_samples) > 1e-12:
        data = shift_waveform(data, offset_samples)
        pilot = shift_waveform(pilot, offset_samples)

    started = time.time()
    row_base = {
        "algorithm": algorithm,
        "file_id": file_id,
        "capture": f"sp{file_id:03d}",
        "injected_offset_ui": float(offset_ui),
        "injected_offset_samples": offset_samples,
        "tr_second_order_enabled": False,
        "calibration_id": int(shared["calibration_id"]),
    }
    try:
        result = rxdsp.dual_dsp_bob_shared_clock_unshared_lo_sig_modified(
            shared["sequence_x"],
            data,
            pilot,
            shared["train_sequence"],
            shared["dsp_symbols"],
            SYMBOL_RATE,
            shared["dsp_symbols"],
            C_SYMBOL_RATE,
            C_ROLL_OFF,
            C_FREQUENCIES,
            shared["alice_photon_number"],
            DAC_RATE,
            ADC_RATE,
            DATA_NUM_SYMBOLS,
            TRAIN_NUM_SYMBOLS,
            ITERATIONS,
            ROLL_OFF,
            frequency_shift=FREQUENCY_SHIFT,
            zc_length=ZC_LENGTH,
            zc_root=ZC_ROOT,
            zc_rate=ZC_RATE,
            Qtone_filtering_cutoff=QTONE_FILTERING_CUTOFF,
            Ctone_filtering_cutoff=CTONE_FILTERING_CUTOFF,
            Ptone_filtering_cutoff=PTONE_FILTERING_CUTOFF,
            process_subframes=PROCESS_SUBFRAMES,
            subframe_length=SUBFRAME_LENGTH,
            fir_size=FIR_SIZE,
            excl=EXCL,
            pilot_phase_filtering_size=PILOT_PHASE_FILTERING_SIZE,
            schema=SCHEMA,
            debug=DEBUG,
            electronic_sequence=shared["elec_raw"],
            electronic_shot_sequence=shared["shot_raw"],
            _tr_2nd_en=False,
        )

        snr, eta, vel, transmittance, excess_noise, legacy_skr = DefaultEstimator.estimate_noshot(
            result[1][0, :],
            result[0][0, :],
            shared["alice_photon_number"],
            result[2][0, :],
        )
        excess_noise_for_skr, skr = asymptotic_point_skr(
            alice_photon_number=shared["alice_photon_number"],
            transmittance=transmittance,
            excess_noise_estimate=excess_noise,
            eta=eta,
            vel=vel,
        )
        timing_overhead = algorithm_overhead_fraction(algorithm)
        return {
            **row_base,
            "dsp_success": True,
            "error": "",
            "snr": float(snr),
            "eta": float(eta),
            "vel": float(vel),
            "transmittance": float(transmittance),
            "excess_noise_alice": float(excess_noise),
            "excess_noise_for_point_skr": float(excess_noise_for_skr),
            "skr_legacy_negative_xi_gate": float(legacy_skr),
            "skr": float(skr),
            "skr_policy": "asymptotic_physical_boundary_point_estimate",
            "snr_tr": float(result[3]),
            "valid_symbols": int(result[0].shape[1]),
            "timing_overhead_fraction": float(timing_overhead),
            "net_skr_after_timing_overhead": float(skr) * (1.0 - timing_overhead),
            "elapsed_s": time.time() - started,
        }
    except Exception as exc:
        return {
            **row_base,
            "dsp_success": False,
            "error": repr(exc),
            "snr": np.nan,
            "eta": np.nan,
            "vel": np.nan,
            "transmittance": np.nan,
            "excess_noise_alice": np.nan,
            "excess_noise_for_point_skr": np.nan,
            "skr_legacy_negative_xi_gate": np.nan,
            "skr": np.nan,
            "skr_policy": "asymptotic_physical_boundary_point_estimate",
            "snr_tr": np.nan,
            "valid_symbols": 0,
            "timing_overhead_fraction": algorithm_overhead_fraction(algorithm),
            "net_skr_after_timing_overhead": np.nan,
            "elapsed_s": time.time() - started,
        }


def main() -> None:
    args = parse_args()
    result_dir = args.result_dir
    csv_path = result_dir / RUNS_CSV.name
    rows = pd.read_csv(csv_path) if csv_path.exists() and not args.overwrite else pd.DataFrame()
    done = set() if args.overwrite else completed_keys(rows)

    print("=" * 78)
    print("First-order timing-recovery system-level metric test")
    print(f"Files: {args.file_ids}")
    print(f"Algorithms: {args.algorithms}")
    print(f"Injected offsets [UI]: {args.offset_ui}")
    print(f"Noise calibration: spne{args.calibration_id}/spnt{args.calibration_id}")
    print(f"Output CSV: {csv_path}")
    print("Second-order TR/FLL: disabled for this first-order comparison")
    print("=" * 78)

    shared = load_shared_data(args.calibration_id)
    for algorithm in args.algorithms:
        rxdsp = load_rxdsp_variant(algorithm)
        for file_id in args.file_ids:
            for offset_ui in args.offset_ui:
                key = (
                    algorithm,
                    int(file_id),
                    round(float(offset_ui), 9),
                    int(args.calibration_id),
                )
                if key in done:
                    print(f"skip {algorithm} sp{file_id:03d} offset={offset_ui:+.3f} UI")
                    continue
                print(f"run  {algorithm} sp{file_id:03d} offset={offset_ui:+.3f} UI")
                row = run_one(
                    rxdsp=rxdsp,
                    algorithm=algorithm,
                    file_id=file_id,
                    offset_ui=float(offset_ui),
                    shared=shared,
                )
                append_row(csv_path, row)
                status = "ok" if row["dsp_success"] else "fail"
                print(
                    f"  {status}: SNR={row['snr']:.4g}, "
                    f"T={row['transmittance']:.4g}, "
                    f"xi={row['excess_noise_alice']:.4g}, "
                    f"SKR={row['skr']:.4g}"
                )

    print(f"\nSaved: {csv_path}")
    print("Next: python .\\tr_algorithm_tests\\system_tests\\plot_first_order_system_results.py")


if __name__ == "__main__":
    main()
