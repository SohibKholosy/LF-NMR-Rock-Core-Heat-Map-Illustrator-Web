# LF-NMR Rock Core Heat Map Illustrator v0.6

Windows 10/11 research prototype for GeoSpec 2 MHz **separate 1D T1 and T2** measurements.

## Start
Install Python 3.14, then double-click `Install_Once.bat` and `Start_LF_NMR.bat`. Or from CMD run `py -3.14 -m pip install -r requirements.txt` followed by `py -3.14 app.py`.

## Main workflow
1. Import **T1 porosity** and **T2 porosity** files. They must be processed GeoSpec 1D spectra with relaxation time (ms), incremental porosity fraction, cumulative porosity fraction.
2. Select equal-rank or independent assumption and click **Generate model map**. Neither is an experimental 2D reconstruction.
3. Use **Gradient**, **Map rendering**, **Display smoothing**, and **Display interpolation** to tune the map. The default rendering combines a smooth heatmap and subtle contour lines. These are presentation controls only.
4. Toggle **Show cumulative porosity (secondary axes)** to show measured 1D cumulative curves alongside incremental curves. They are not computed from the joint model.
5. Toggle **Show 3D model** for a smoothed surface. Drag the 3D panel title bar to reposition, or choose Right/Left/Bottom/Top/Floating. Rotate by dragging within the 3D chart.
6. Enable **Select region with mouse** and drag rectangles on the heatmap. The region share is the sum of normalized hypothetical joint masses at selected grid-cell centers. It is **not** calibrated fluid content, porosity or kerogen/bitumen mass. Overlapping regions should not be summed.
7. Enter **Sample information** on the right. Hide/show it from the View menu.
8. **Export ALL numerical data CSV**: original imported real/imaginary signal numbers, original T1/T2 1D porosity numbers, the hypothetical model grid, selected regions, and a JSON with metadata, source SHA-256 hashes and warnings. The exported numerical model is not smoothed or interpolated for display. **Export chart PNG** saves a 300 dpi figure.

## v0.6 visualization improvements
- Expanded scientific colour gradients, including perceptually useful sequential and diverging maps.
- Smooth, high-resolution interpolation in log-relaxation space.
- Optional contour overlays or contour-only display.
- Refined marginal distributions with filled curves and clearer axes.
- Smoothed 3D surface with improved viewing angle and colour scale.
- Explicit separation between display smoothing and the underlying numerical model.

## Format support
- GeoSpec signal: four columns, time (ms), real channel, repeated time (ms), imaginary channel; quoted tab-separated exports accepted.
- GeoSpec porosity: three columns, relaxation time (ms), incremental porosity fraction, cumulative porosity fraction; supports ODS containers and quoted tab-separated exports.

## Scientific integrity
**No genuine 2D T1-T2 correlation can be inferred from independent 1D distributions alone.** The joint grid is an explicitly model-based illustrative coupling. Equal-rank and independent pairings are alternative assumptions; they are not inverse Laplace reconstructions. Quantifying a region gives a fraction of the hypothetical normalized coupling, not oil/water, pore-fluid mass, kerogen, bitumen, or absolute porosity. T1 and T2 total porosity values are retained independently.

Literature context: Benjamini & Basser, *Marginal distributions constrained optimization (MADCO)*. MADCO needs some correlated measurements in addition to 1D marginals; this app is **not** an implementation of MADCO.

## Validation
Numerical tests are provided. The GUI is a research prototype and should be tested on Windows 10/11 before operational use. No installer EXE is included.

## Independent 1D fits
After importing each signal file, click **Fit T1 signal (1D-ILT)** or **Fit T2 signal (1D-ILT)**. This exploratory regularized nonnegative inversion uses an ideal inversion-recovery model for T1 and an exponential CPMG model for T2, zero baseline, and heuristic sign reversal when needed. It is not calibrated phase correction. Fit curves and distributions are included in the numeric CSV export. Verify the true acquisition sequence and processing assumptions before scientific interpretation.
