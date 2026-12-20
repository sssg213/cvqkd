"""Cubic-spline noise processing with one final accumulated clock estimate."""
from pathlib import Path
import gc
import numpy as np
from streaming_spline_resampler import StreamingSplineResampler


def common_output_count(requested, input_samples, epsilon, payload=20480):
    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or abs(epsilon) >= 0.01:
        raise ValueError("Invalid final accumulated frequency")
    ratio = 1.0 / (1.0 - epsilon)
    available = int(np.floor((int(input_samples) - 1) / ratio)) + 1
    count = min(int(requested), available) // int(payload) * int(payload)
    if count < payload or (count - 1) * ratio > input_samples - 1:
        raise ValueError("Insufficient common noise length")
    return count


def save_final_ppm_noise(electronic, total, *, epsilon, output_count,
                         cache_dir, lineareq, fftsize=4096, sps=4,
                         adc_rate=5e9, symbol_rate=0.5e9, roll_off=0.3,
                         frequency_shift=1e9):
    """Both records start at zero and use p[j]=j/(1-final_epsilon)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ratio = 1.0 / (1.0 - float(epsilon))
    information = dict(noise_frequency_source="final_accumulated_frequency",
                       noise_final_frequency_ppm=float(epsilon) * 1e6,
                       noise_fixed_ratio=ratio,
                       noise_output_samples=int(output_count),
                       noise_first_source_position=0.0,
                       noise_last_source_position=(output_count - 1) * ratio,
                       noise_next_source_position=output_count * ratio)
    for kind, data in (("electronic", electronic), ("total", total)):
        if (output_count - 1) * ratio > len(data) - 1:
            raise ValueError(f"{kind}: fixed-rate positions exceed the recording")
        print("STAGE final-ppm noise", kind, information["noise_final_frequency_ppm"], flush=True)
        spline = StreamingSplineResampler(data, initial_position=0.0)
        corrected = np.empty(output_count, dtype=np.complex128)
        for offset in range(0, output_count, 131072):
            stop = min(output_count, offset + 131072)
            positions = np.arange(offset, stop, dtype=np.float64) * ratio
            corrected[offset:stop] = spline.sample(positions)[0]
        del spline
        filtered = lineareq(0, corrected, fftsize, sps, adc_rate,
                           symbol_rate, roll_off, frequency_shift)
        np.save(cache_dir / f"{kind}_final_ppm.npy", filtered)
        information[f"{kind}_input_samples"] = len(data)
        information[f"{kind}_filtered_symbols"] = len(filtered)
        del filtered, corrected
        gc.collect()
    return information
