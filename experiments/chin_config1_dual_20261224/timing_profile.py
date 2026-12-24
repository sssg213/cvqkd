"""Loop settings used by the 2026-12-24 comparison.

Extracted from run_separate_timing_batch_phase_gain4.py. Each tuple stores
the detector module, original receiver variant and mode-1 gain multiplier.
The comparison uses the detector and gain only.
"""

MODE2_GAIN = 5.0
ALGORITHMS = {
    "godard": ("godard_streaming_fft_spline", "rxdsp_overlapFFT_godard_final_ppm_noise_lowmem", 1.0),
    "gardner": ("gardner_same_loop_fft_spline", "rxdsp_overlapFFT_gardner_same_loop_lowmem", 4.5),
}
