# LF-NMR Rock Core Analyzer v0.7

Windows 10/11 research prototype for GeoSpec 2 MHz **separate 1D T1 and T2** measurements.

## Start
For the easiest setup, [download the portable Windows ZIP](https://github.com/SohibKholosy/LF-NMR-Rock-Core-Heat-Map-Illustrator-Web/releases/download/desktop-v0.7-preview.4/LF-NMR-Windows-x64.zip), select **Extract All**, then run **LF-NMR.exe**. Keep the supporting folder with it. No batch files or Python installation are needed.

For source code, extract the whole repository into a writable folder. Install 64-bit Python 3.12 with the Windows launcher or add Python to PATH. The scripts also look for 64-bit Python 3.11, 3.13 and 3.14. Double-click `desktop/Start_LF_NMR.bat`. First startup uses `Install_Once.bat` to install dependencies into `.venv` and requires internet access. Leave the console open until the window appears. You can run the installer separately to repair dependencies.

If setup fails, copy the first error shown in the console. If you moved an existing source installation, rename the desktop folder's `.venv` directory and start again.

## Immediate property results

In **Core comparison • 1D**, choose a property. No study CSV is required. The panel always uses imported GeoSpec porosity distributions, independently of the source selected for the study. Raw signal amplitude alone has no absolute porosity scale.

- **porosity_pct** displays 100 times the sum of incremental fractions for each file separately. Confirm these are instrument-scaled pore volume fractions on a fully saturated sample. Normalized distributions or arbitrary amplitudes cannot supply absolute porosity.
- **permeability_mD** uses the empirical Schlumberger–Doll Research (SDR) relationship k = A × (scale × φ)^m × T2lm^n. The baseline uses the T2 incremental sum as φ (fraction), the weighted geometric mean in ms, and A = 4 mD/ms² as an illustrative sandstone assumption. This is a screening estimate, independent of the Fajt study. It assumes fully water-saturated, appropriately scaled data. Verify lithology, temperature, fluid and echo-spacing effects locally. Dry samples and T2 totals at or above one suppress the estimate.
- Leave **Porosity scale** at 1 and **SDR coefficient A** at 4 for the baseline. Edit A, the porosity exponent m (default 4), the T2 exponent n (default 2), or the porosity multiplier to see a live adjusted estimate beside the fixed baseline. Use positive finite values. A has units mD/ms^n and should be fitted jointly with m and n using reference cores. **Reset SDR and scale** restores 4, 4, 2 and 1 respectively. These factors persist across imports and in sessions. They never change the spectra or the map. Validate on independent cores before interpretation. The separate CSV calibration uses the bulk ratio regression described below and does not set these factors.
- Mineral fractions and wettability indices cannot be recovered uniquely from independent T1 and T2. Those choices show the required reference measurement and, if available, the bulk ratio as context only.

Numerical export includes **exploratory_properties.csv** with the source assumptions, values and factors.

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

## Desktop v0.7 analysis

- Equal rank intersects cumulative probability intervals of the two sorted spectra. The independent alternative uses their normalized outer product. The additional mixture averages the two grids with equal weights as a sensitivity example. All preserve each normalized 1D marginal. Older versions blurred equal rank before integration, so results can differ.
- The color field uses interpolation between log-time coordinates and optional Gaussian smoothing in bin units. White contours are display guides. The cyan outline follows the raw superlevel set at the chosen percentage of maximum unsmoothed bin mass. Its edges are halfway between centers in log space, clipped at the chart limits. The percentage sums whole bins including ties and disconnected components. It measures modeled mass, independent of area or pixel brightness. Raw bin masses depend on input binning.
- Scientific views compare incremental and cumulative fractions on each original time axis. Statistics use incremental weights and population standard deviation. Median is the first bin reaching half mass and mode the first maximum. Markers show interior local maxima with prominence at least 5% of the largest increment. These exploratory peaks do not establish distinct pore populations.
- File → Save session embeds spectra, signals, metadata, source hashes, model choice, regions and display controls in plain JSON. Open session recomputes the model, region shares and requested fits from the saved inputs. Use separate export directories per analysis to avoid mixing results. The View menu restores hidden panels.
- Rotate the 3D view by dragging or entering angles. Its PNG uses a separate 2700 × 2100 canvas. The display surface samples up to 100 points per axis and export up to 300.

## Windows packaging and verification

The desktop workflow runs Ruff and pytest on Windows and builds an unsigned PyInstaller folder. Extract the entire LF-NMR-Windows-x64 artifact and run LF-NMR.exe beside its bundled dependencies. To build locally after installation, run in CMD

```
.venv\Scripts\python -m pip install pytest ruff pyinstaller
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m PyInstaller --noconfirm --windowed --onedir --name LF-NMR --collect-all odf app.py
```

Local validation uses synthetic data and Qt offscreen on Linux. Windows launchers, executable startup, display scaling, native dialogs and manual mouse interactions still need verification. Before operational use, repeat imports with representative instrument exports on a clean Windows machine, compare known ROI totals, drag and rotate, reopen a session, and inspect both PNGs and CSVs. No experimental calibration is supplied.

## Independent 1D core comparison

Fajt M., Mazur-Rosmus W., Stefańska A., Kochman A. & Krzyżak A. (2024). [Chert outcrops differentiation by means of low-field NMR relaxometry](https://doi.org/10.1038/s41598-024-75945-6). Scientific Reports 14, 25280. See especially Fig. 5f,j. The app implements the separate 1D log means and optional raw difference approach. The authors also used experimental 2D measurements and PCA. Their chert observations are not universal thresholds.

1. Enter a unique Sample ID. Load both independent distributions from the same core in the same state. Choose **GeoSpec distributions**, specify the state and click **Plot log means**. For each axis the app computes exp(sum(w × ln(time in ms)) / sum(w)) using incremental values. The bulk ratio divides T1lm by T2lm. It requires no joint map. The standard numerical export includes this calculation from the imported distributions when both are present.
2. Alternatively load both raw signals and choose **Raw IR / CPMG fits**. Verify acquisition sequence, phase, polarity, residuals, time coverage and comparable acquisition conditions first. The app uses its own exploratory ridge inversion described above. It does not reproduce the paper's exact solver.
3. For **Saturated minus dry**, save a Dry JSON session containing both dry signals. Load both saturated signals, set the identical Sample ID and Water saturated state, then select the dry session when prompted. Only proceed with matched sample, timing, gain, amplitude scale, phase and sequences. The program checks IDs and time grids and subtracts the dry real channels before inversion. Differences can reflect experimental mismatch or noise. They do not independently establish movable water volume.
4. Use **Add core to study CSV** to create or append a study. Save separate studies for different states, measurement sources and protocols. Keep one row per independent core. Keep raw data and sessions for provenance. Review acquisition compatibility manually. The lower-right Context help panel explains controls on hover, click and keyboard focus. Restore it from View.

### Exploratory local calibration

This optional statistical extension was not proposed or validated by Fajt et al. A ratio alone cannot uniquely identify rock properties. No universal coefficients are supplied.

- In a copy of the study CSV, mark independent calibration cores as `train` under `role`. Enter measured values in the chosen column. Use consistent reference conditions and units. Routine core analysis can supply porosity (%) and permeability (mD). Quartz and calcite weight percentages require mineral analysis such as quantitative XRD. Amott–Harvey and USBM indices require corresponding wettability experiments. Keep remaining cores as `predict` with blank targets initially.
- Choose a target and **Test local calibration**. The software minimum is five training cores with three distinct ratios and varying targets. This is a computational guard, not evidence of sufficient sample size. Use representative data, adequate replication and separate groups for related plugs. Do not use the same rock for training and blind assessment.
- The fit is ordinary least squares against ln(T1lm/T2lm). Only permeability uses a log response, yielding a back-transformed median under log-normal errors. Predictions outside the observed ratio range or physical target bounds are withheld. Model-based 95% prediction intervals assume independent, Gaussian, constant-variance errors on the fitted scale. Bounds are untruncated and can exceed physical limits. Training R² is not independent validation.
- Archive the input CSV and initial estimates. Add lab results for held-out cores without changing roles, training data or methods, then rerun into another file. Compare estimates to the archived values. Errors are predicted minus measured. Investigate bias, interval coverage and outliers before considering any field use. No predictive performance has been demonstrated on your samples.

## Williamson pseudo-2D relaxation fit

1. Import **T1 signal** (signed inversion recovery) and **T2 signal** (CPMG) for the same sample, saturation state, field and temperature. Check phase and use time in milliseconds. The fitter uses the real channel, accepts reversed polarity and expects a zero crossing in T1. It cannot recover the published signal fit from porosity distributions alone.
2. Click **Fit Williamson P2DRM**. Choose **A** (lognormal) or **B** (inverse gamma). Both include a separate point mass. Leave bulk correction unchecked to fit a nonnegative K, or supply measured bulk T1 and T2 in ms. Do not enter rock log means as bulk values.
3. Click **Fit signals**. Inspect both residual plots, compare the two models and check parameter warnings. The colored trace represents the dominant functional relationship. Color encodes modeled probability per logarithmic T2 bin. The diamond represents the separate point mass. Neither trace thickness nor marker size represents experimental spread. Noise refits (50, 200 or 1000) are optional and cancellable.
4. Save the graph using the dialog toolbar. Close the dialog and use **Export ALL numerical data CSV**. Archive each model in its own folder. The last fit produces P2DRM_T1.csv, P2DRM_T2.csv, P2DRM_trace.csv and P2DRM_fit.json. The latter includes source references, coefficients, noise percentiles, warnings, the point mass and its coordinates. Replacing a signal clears the fit. Sessions retain inputs and fit settings. Fit again after reopening.

### Model and scope

Adapted from N. H. Williamson, M. Röding, P. Galvosas, S. J. Miklavcic and M. Nydén, [Obtaining T1–T2 distribution functions from 1-dimensional T1 and T2 measurements: The pseudo 2-D relaxation model](https://doi.org/10.1016/j.jmr.2016.06.009), Journal of Magnetic Resonance 269 (2016), 186–195, Eqs. 6–11 and 14–17. See the [corrigendum](https://doi.org/10.1016/j.jmr.2016.08.014), JMR 271 (2016), 110. The two-stage approach is also described by Williamson et al., *The pseudo 2-D relaxation model for obtaining T1–T2 relationships from 1-D T1 and T2 measurements of fluid in porous media* (2017 manuscript, Eqs. 2 and 9).

Fit the CPMG decay first, estimating the distributed T2 population, its weight and a discrete component. For model A, center = exp(μ) ms and shape = σ. For B, center = β/α ms and shape = α. For the distributed part use 1/T1 = K + ε/T2. The fitted T2 parameters and weights are shared with the T1 fit. Instead of evaluating transformed densities directly, forward integration uses E[exp(−t/T1)] = exp(−Kt) E[exp(−εt/T2)], equivalent to the corrected change of variable. Recovery uses 1 − 2 E[exp(−t/T1)] with a signed gain. The discrete component has its own T1 ≥ T2. If bulk times are supplied, K = 1/T1bulk − ε/T2bulk. The surface-dominated limit 1/ε is conditional on this model and differs from the ratio of log means.

Implementation choices include ideal pulses, zero offset, independent gains, a single fluid with a dominant fast-diffusion relationship, K ≥ 0, 0.0001 ≤ ε ≤ 1, and bounded multistart least squares (six T2 starts, four T1 starts). Lognormal integration uses 64-point Gauss–Hermite quadrature. The inverse gamma decay is analytic. Trace density is per unit linear arc length and bin mass is calculated by CDF differences. Trace exports cover the central 99.998% of the distributed component, with a narrower central range for display. Noise percentiles come from Gaussian perturbations at the fitted residual standard deviation and warm-started refits. They omit systematic error, alternate minima and model selection uncertainty.

This is an independent adaptation. It does not reproduce the authors' MATLAB optimizer or establish a measured 2D correlation, saturation, pore populations or wettability. Compare with independent experimental 2D data before interpreting a new lithology. Existing equal-rank, independent and mixture grids stay separate from the signal fits.
