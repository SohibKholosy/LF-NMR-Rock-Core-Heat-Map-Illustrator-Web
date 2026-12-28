"""LF-NMR Rock Core Analyzer v0.7 | GeoSpec-focused desktop application."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
from PySide6.QtCore import QEvent, QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from scipy.ndimage import gaussian_filter, zoom

import p2drm
import relaxation_view
from analysis import (
    contour_mass,
    coupling,
    fit_1d,
    read_porosity,
    read_signal,
    region_fraction,
    sha256,
    signal_data,
    spectrum,
    summary,
)
from core_study import (
    DOI,
    KINDS,
    REFERENCE,
    TARGETS,
    calibrate,
    descriptor,
    from_signals,
    quick_values,
    read_study,
    study_row,
)

METHODS = ["rank", "independent", "mixture"]
HELP = {
    "3D": "Show or hide the 3D model. Drag its title bar to dock left, right, top or bottom; double-click the title bar to float it. Drag the mouse on the 3D plot to rotate.",
    "Cumulative": "Cumulative porosity is the running sum of measured incremental porosity. The red line has its own secondary axis. This is a 1D GeoSpec output, not a 2D-derived quantity.",
    "Map": "The map is a hypothetical coupling of separate 1D spectra, not measured 2D data. Equal-rank and independent pairing are alternative assumptions. Smooth display, contours and 3D surface are visual interpolation only; exported model numbers remain unsmoothed.",
    "Region": "Check Select region, then drag on the 2D map. Region percentage is normalized assumed joint probability, NOT calibrated fluid mass, porosity, oil or water fraction.",
    "Export": "Exports original imported numeric signals (real/imaginary), original 1D porosity distributions, a modeled joint grid, region results and a metadata/assumptions JSON. Source files remain unchanged.",
    "Color": "Gradient, gamma, intensity limits, interpolation and display smoothing affect appearance only. The numerical model, exported grid and selected-region calculations remain unchanged.",
    "Metadata": "Edit sample and core identifiers, well, formation, depth, lithology, instrument and experiment details. Metadata are included in the JSON export.",
    "Files": "GeoSpec signals: 4 columns (time ms, real, time ms, imaginary). Porosity: 3 columns (T1 or T2 ms, incremental fraction, cumulative fraction).",
}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LF-NMR Rock Core Analyzer v0.7 | GeoSpec 2 MHz")
        self.resize(1280, 800)
        self.spectra = {}
        self.signals = {}
        self.fits = {}
        self.sources = {}
        self.joint = None
        self.regions = []
        self.selector = None
        self.map_ax = None
        self.p2_options = relaxation_view.options({})
        self.p2_result = None
        self.method = "rank"
        self.fig = Figure(figsize=(9, 7), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        root = QWidget()
        self.setCentralWidget(root)
        row = QHBoxLayout(root)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(235)
        scroll.setMaximumWidth(300)
        sidebar = QWidget()
        self.sidebar = QVBoxLayout(sidebar)
        scroll.setWidget(sidebar)
        row.addWidget(scroll)
        main = QVBoxLayout()
        row.addLayout(main, 1)
        self.status = QLabel(
            "Import T1 and T2 porosity files. Model is illustrative, not measured 2D correlation."
        )
        self.status.setWordWrap(True)
        main.addWidget(self.status)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        main.addWidget(self.toolbar)
        main.addWidget(self.canvas, 1)
        self.helptext = QTextEdit()
        self.helptext.setReadOnly(True)
        self.helptext.setMinimumHeight(105)
        self.helptext.setPlainText(
            "Hover or click a control for an explanation. Drag on the map after enabling Select region."
        )

        self.setup_controls()
        self.setup_docks()
        self.setup_help()
        self.canvas.mpl_connect("button_press_event", self.chart_click)
        self.draw_welcome()

    def reset_chart(self):
        # Break shared log axis links before Matplotlib resets limits.
        for ax in reversed(self.fig.axes):
            ax.remove()
        self.fig.clear()
        self.toolbar.update()

    def group(self, name):
        box = QGroupBox(name)
        lay = QVBoxLayout(box)
        self.sidebar.addWidget(box)
        return lay

    def explain(self, w, key):
        w.setToolTip(HELP[key])
        w.setProperty("help_key", key)
        w.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Enter, QEvent.MouseButtonPress, QEvent.FocusIn):
            key = obj.property("help_key")
            if obj.property("guide"):
                self.helptext.setPlainText(obj.property("guide"))
            elif key:
                self.helptext.setPlainText(HELP[key])
        return super().eventFilter(obj, event)

    def fit_p2(self):
        try:
            p2drm.prepare(self.signals)
        except ValueError as exc:
            self.error(str(exc))
            return
        dialog = relaxation_view.RelaxationView(self)
        dialog.exec()
        dialog.deleteLater()

    def study_controls(self):
        g = self.group("Core comparison • 1D")
        self.source_mode = QComboBox()
        self.source_mode.addItems(
            ["GeoSpec distributions", "Raw IR / CPMG fits", "Saturated minus dry"]
        )
        g.addWidget(self.source_mode)
        self.state = QComboBox()
        self.state.addItems(
            ["Unspecified", "Water saturated", "Dry", "Other controlled state"]
        )
        g.addWidget(self.state)
        for label, save in [("Plot log means", False), ("Add core to study CSV", True)]:
            b = QPushButton(label)
            b.clicked.connect(lambda checked=False, s=save: self.core_view(s))
            g.addWidget(b)
        self.target = QComboBox()
        self.target.addItems(list(TARGETS))
        g.addWidget(QLabel("Property • GeoSpec distributions"))
        g.addWidget(self.target)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.result.setStyleSheet("padding: 6px; border: 1px solid #779ca7;")
        g.addWidget(self.result)
        self.phi_scale = QDoubleSpinBox()
        self.sdr_a = QDoubleSpinBox()
        self.sdr_m = QDoubleSpinBox()
        self.sdr_n = QDoubleSpinBox()
        self.sdr_controls = [
            (self.phi_scale, "Porosity scale", 1),
            (self.sdr_a, "SDR coefficient A", 4),
            (self.sdr_m, "m • porosity exponent", 4),
            (self.sdr_n, "n • T2 exponent", 2),
        ]
        for w, label, default in self.sdr_controls:
            w.setDecimals(5)
            w.setRange(0.00001, 100000)
            w.setSingleStep(0.1)
            w.setValue(default)
            g.addWidget(QLabel(label))
            g.addWidget(w)
            w.valueChanged.connect(self.refresh_result)
        self.reset_sdr = QPushButton("Reset SDR and scale")
        self.reset_sdr.clicked.connect(self.reset_parameters)
        g.addWidget(self.reset_sdr)
        self.state.currentIndexChanged.connect(self.refresh_result)
        self.target.currentIndexChanged.connect(self.refresh_result)
        self.refresh_result()
        b = QPushButton("Test local calibration")
        b.clicked.connect(self.compare_lab)
        g.addWidget(b)
        link = QLabel(f'1D method • <a href="{DOI}">Fajt et al. (2024)</a>')
        link.setOpenExternalLinks(True)
        link.setWordWrap(True)
        self.hint(link, REFERENCE)
        g.addWidget(link)

    def quick_row(self):
        return quick_values(
            self.spectra,
            self.phi_scale.value(),
            self.sdr_a.value(),
            self.state.currentText(),
            m=self.sdr_m.value(),
            n=self.sdr_n.value(),
        )

    def refresh_result(self, *_):
        row = self.quick_row()
        target = self.target.currentText()
        lines = []
        if target == "porosity_pct":
            lines.append("GeoSpec totals • apparent porosity")
            for k in KINDS:
                if k not in self.spectra:
                    continue
                val = row[k + "_reported_pct"]
                scaled = row[k + "_scaled_pct"]
                if val == "":
                    lines.append(f"{k} • check fraction units")
                    continue
                if val == 100:
                    lines.append(f"{k} • total 1, check normalization")
                    continue
                lines.append(f"{k}   {val:.5g}%")
                if self.phi_scale.value() != 1:
                    label = f"{scaled:.5g}%" if scaled != "" else "check scale"
                    lines.append(f"Adjusted {k}   {label}")
            if not self.spectra:
                lines.append("Import a T1 or T2 porosity file.")
            lines.append("Verify instrument calibration and saturation.")
        elif target == "permeability_mD":
            lines.append("SDR permeability • estimated")
            for key, label in [
                ("T2lm_ms", "T2 log mean"),
                ("T2_reported_pct", "T2 input"),
                ("baseline_SDR_mD", "Baseline"),
                ("scenario_SDR_mD", "Adjusted"),
            ]:
                value = row[key]
                if value == "" or (label == "Adjusted" and not self.adjusted()):
                    continue
                unit = {"T2lm_ms": "ms", "T2_reported_pct": "%"}.get(key, "mD")
                lines.append(f"{label}   {value:.5g} {unit}")
            lines.append(row["status"])
        else:
            method = "XRD" if "XRD" in target else target.replace("_", "–")
            lines.append(f"Requires {method} measurements or a calibrated study.")
            if all(k in self.spectra for k in KINDS):
                ratio = descriptor(self.spectra)["ratio"]
                lines.append(f"Bulk T1lm/T2lm = {ratio:.4g} (descriptor only)")
        self.result.setText("\n".join(lines))
        for w in (self.sdr_a, self.sdr_m, self.sdr_n):
            w.setEnabled(target == "permeability_mD")
        self.reset_sdr.setEnabled(self.adjusted())
        self.phi_scale.setEnabled(target in ("porosity_pct", "permeability_mD"))

    def adjusted(self):
        return any(w.value() != default for w, _, default in self.sdr_controls)

    def reset_parameters(self):
        for w, _, default in self.sdr_controls:
            with QSignalBlocker(w):
                w.setValue(default)
        self.refresh_result()

    def core_view(self, save=False):
        try:
            mode = self.source_mode.currentIndex()
            state = self.state.currentText()
            name = self.fields["Sample ID"].text().strip()
            if save and (not name or state == "Unspecified"):
                raise ValueError("Set Sample ID and sample state before adding a core.")
            source = self.source_mode.currentText()
            suffix = "signal" if mode else "porosity"
            hashes = [
                self.sources[k + "_" + suffix]["sha256"]
                for k in KINDS
                if k + "_" + suffix in self.sources
            ]
            dry = None
            if mode == 2:
                if state != "Water saturated" or not name:
                    raise ValueError(
                        "Load saturated signals, set Sample ID and choose Water saturated."
                    )
                path, _ = QFileDialog.getOpenFileName(
                    self, "Matched dry session", "", "JSON (*.json)"
                )
                if not path:
                    return
                d = json.loads(Path(path).read_text(encoding="utf8"))
                if d.get("state") != "Dry" or d["sample"]["Sample ID"].strip() != name:
                    raise ValueError(
                        "Dry session must have the same Sample ID and Dry state"
                    )
                if (
                    QMessageBox.question(
                        self,
                        "Confirm matched signals",
                        "Same core, timing, gain, phase, averaging scale and IR/CPMG sequences?",
                    )
                    != QMessageBox.Yes
                ):
                    return
                dry = d["signals"]
                hashes.append(sha256(path))
                state = "Differential"
            if not all(k in (self.signals if mode else self.spectra) for k in KINDS):
                raise ValueError("Import both T1 and T2 files for the chosen source.")
            spectra, diag = (
                from_signals(self.signals, dry) if mode else (self.spectra, {})
            )
            row = study_row(name, state, source, spectra, diag, "|".join(hashes))
            self.disable_selector()
            self.map_ax = None
            self.reset_chart()
            axes = self.fig.subplots(2, 1, sharex=True)
            for ax, k, color in zip(axes, KINDS, ["#036980", "#b65316"]):
                v = spectra[k]
                lm = row[k + "lm_ms"]
                ax.semilogx(
                    v["time_ms"],
                    100 * v["incremental"] / sum(v["incremental"]),
                    color=color,
                )
                ax.axvline(lm, ls="--", color=color, label=f"{k} log mean {lm:.4g} ms")
                ax.set_ylabel("Bin share (%)")
                ax.legend()
                ax.grid(alpha=0.18)
            axes[-1].set_xlabel("Relaxation time (ms) • Fajt et al. (2024)\n" + DOI)
            self.fig.suptitle(
                f"{name} • {state} • {source}\nBulk T1lm / T2lm = {row['ratio']:.4g}",
                fontsize=11,
            )
            self.canvas.draw_idle()
            self.status.setText(
                "Independent 1D descriptor only. No direct rock property inference. "
                + (
                    "Relative residuals "
                    + ", ".join(
                        f"{k} {diag[k + '_relative_residual']:.3g}" for k in KINDS
                    )
                    if mode
                    else ""
                )
            )
            if save:
                path, _ = QFileDialog.getSaveFileName(
                    self,
                    "New or existing study • append one row",
                    "",
                    "CSV (*.csv)",
                    options=QFileDialog.DontConfirmOverwrite,
                )
                if not path:
                    return
                path = Path(path if path.lower().endswith(".csv") else path + ".csv")
                existing = path.exists()
                if existing:
                    rows = read_study(path)
                    if list(rows[0]) != list(row) or any(
                        r["sample_id"].strip().casefold() == name.casefold()
                        or r["source"] != source
                        or r["state"] != state
                        for r in rows
                    ):
                        raise ValueError(
                            "Use a matching study with unique core IDs, same source and state."
                        )
                with path.open("a", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=row.keys())
                    if not existing:
                        writer.writeheader()
                    writer.writerow(row)
                self.status.setText(
                    f"Added {name} to {path.name}. Keep role predict for a blind comparison."
                )
        except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error) as exc:
            self.error(str(exc))

    def compare_lab(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Study with training measurements", "", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            rows = read_study(path)
            target = self.target.currentText()
            results = calibrate(rows, target)
            self.disable_selector()
            self.map_ax = None
            self.reset_chart()
            ax = self.fig.subplots()
            train = [r for r in rows if r["role"] == "train"]
            ax.scatter(
                [float(r["ratio"]) for r in train],
                [float(r[target]) for r in train],
                label="Training lab values",
            )
            for key, marker, label in [
                ("predicted", "x", "Held-out estimates"),
                ("measured", "s", "Held-out lab values"),
            ]:
                data = [r for r in results if r[key] != ""]
                if data:
                    ax.scatter(
                        [float(r["ratio"]) for r in data],
                        [float(r[key]) for r in data],
                        marker=marker,
                        label=label,
                    )
            ax.set(
                xscale="log",
                xlabel="Bulk T1lm / T2lm • Fajt et al. (2024)",
                ylabel=target,
                title="Exploratory local regression",
            )
            if target == "permeability_mD":
                ax.set_yscale("log")
            ax.legend()
            self.canvas.draw_idle()
            errors = [abs(r["error"]) for r in results if r["error"] != ""]
            count = sum(r["predicted"] != "" for r in results)
            self.status.setText(
                f"{count}/{len(results)} held-out estimates within range. "
                + (
                    f"Mean absolute error {np.mean(errors):.4g} ({len(errors)} checked)."
                    if errors
                    else "No independent accuracy check yet."
                )
            )
            dest, _ = QFileDialog.getSaveFileName(
                self, "Save separate estimates and errors", "", "CSV (*.csv)"
            )
            if dest:
                dest = Path(dest if dest.lower().endswith(".csv") else dest + ".csv")
                if dest.resolve() == Path(path).resolve():
                    raise ValueError("Choose a different results file")
                for r in results:
                    r["study_sha256"] = sha256(path)
                self.write_csv(dest, results[0].keys(), [r.values() for r in results])
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            self.error(str(exc))

    def hint(self, w, message):
        w.setProperty("guide", message)
        w.installEventFilter(self)

    def setup_help(self):
        dock = QDockWidget("Context help", self)
        dock.setWidget(self.helptext)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.resizeDocks([dock], [165], Qt.Vertical)
        self.view_menu.addAction(dock.toggleViewAction())
        for w, message in [
            (
                self.source_mode,
                "Choose processed distributions or fit separate raw signals. Differential mode subtracts matched dry signals before fitting. Verify phase, gain, and inversion recovery / CPMG assumptions.",
            ),
            (
                self.state,
                "Record sample preparation. Save a Dry session with both raw signals before using the saturated minus dry option.",
            ),
            (
                self.target,
                "Select a property for immediate GeoSpec totals or exploratory SDR permeability. Raw signal amplitudes have no absolute porosity scale. Mineralogy and wettability require independent references.",
            ),
            (
                self.phi_scale,
                "Optional multiplier for the imported fractions. Use a factor established from comparable reference cores. Leave at 1 for original totals.",
            ),
            (
                self.sdr_a,
                "SDR permeability in mD = A × φ^m × T2lm^n. Use a coefficient fitted with porosity as a fraction and T2 in ms. Changing n changes the units of A.",
            ),
            (
                self.sdr_m,
                "Exponent on scaled T2 porosity. With φ below one, raising m reduces estimated permeability. Baseline m = 4.",
            ),
            (
                self.sdr_n,
                "Exponent on the T2 log mean in milliseconds. Baseline n = 2. Validate the fitted parameters on independent cores.",
            ),
            (
                self.reset_sdr,
                "Restore the baseline A = 4, m = 4, n = 2 and porosity scale = 1. Imported data remain unchanged.",
            ),
            (
                self.levels,
                "Choose the number of visual contour levels. Raw cutoff calculations stay unchanged.",
            ),
            (
                self.threshold,
                "Include every raw grid bin at or above this percentage of the peak bin. The result sums modeled mass across all islands.",
            ),
            (
                self.outline,
                "Show the cyan boundary of the raw bins included in the cutoff calculation.",
            ),
            (self.azimuth, "Rotate the 3D camera horizontally in degrees."),
            (
                self.elevation,
                "Tilt the 3D camera above or below the surface in degrees.",
            ),
            (self.canvas3d, HELP["3D"]),
            (
                self.canvas,
                "Use the toolbar to zoom or pan. On a model map, turn off navigation before dragging a region.",
            ),
            (
                self.smooth,
                "Blur the displayed intensity in bin units. Zero disables Gaussian smoothing.",
            ),
            (
                self.gamma,
                "Adjust color contrast. Values below one brighten weak intensities.",
            ),
            (
                self.resolution,
                "Choose how many display intervals to draw between adjacent raw bins.",
            ),
            (
                self.vmin,
                "Set the lower color scale limit as a fraction of displayed peak intensity.",
            ),
            (self.vmax, "Set the upper color scale limit. Keep it above the minimum."),
            (
                self.viewstyle,
                "Switch between a heat map, contour bands or a combined view.",
            ),
            (self.cmap, "Change the palette for the map and 3D surface."),
        ]:
            self.hint(w, message)
        messages = {
            "Plot log means": "Plot separately normalized 1D spectra and their weighted geometric means. The ratio describes the whole sample. "
            + REFERENCE,
            "Add core to study CSV": "Append one core to a new or existing study. Use comparable acquisitions. Fill lab columns later and mark calibration cores train, leaving independent cores as predict.",
            "Test local calibration": "Choose a study CSV with at least five training cores and one predict row. Fit a local trend against log ratio. Save estimates separately and rerun with held-out measurements to check errors. This regression is an exploratory extension.",
            "Clear regions": "Remove all selected rectangles and their numerical results from this analysis.",
            "Return to model": "Redisplay the last generated map without clearing your regions.",
            "Compare T1 and T2": "Overlay the two original incremental and cumulative curves and highlight interior peaks.",
            "Export chart PNG (300 dpi)": "Save the currently visible central plot at 300 dpi.",
            "Export 3D model PNG (300 dpi)": "Save a larger rendering of the illustrative surface at the current camera angle.",
        }
        for b in self.findChildren(QPushButton):
            label = b.text()
            if label.startswith("Fit "):
                self.hint(
                    b,
                    "Fit an exploratory nonnegative 1D spectrum. T1 assumes inversion recovery and T2 assumes CPMG. Check the residual and signal polarity.",
                )
            elif label.endswith("distribution"):
                self.hint(
                    b,
                    "Review the imported distribution, cumulative curve, weighted statistics and interior peaks.",
                )
            elif label in messages:
                self.hint(b, messages[label])
        for key, w in self.fields.items():
            self.hint(
                w,
                key
                + " • "
                + (
                    "Use a unique core identifier for the study and the same ID for paired dry and saturated sessions."
                    if key == "Sample ID"
                    else "Enter measured sample metadata. Saved with the session and JSON export. This field does not train a model."
                ),
            )
        for w in self.toolbar.findChildren(QToolButton):
            if w.toolTip():
                self.hint(w, w.toolTip())
        for menu in self.findChildren(QMenu):
            menu.hovered.connect(
                lambda a: self.helptext.setPlainText(
                    {
                        "Open session…": "Restore data, sample information, fits and regions from a saved session.",
                        "Save session…": "Save data, sample information and analysis settings in a portable JSON file.",
                    }.get(a.text(), "Show or hide the " + a.text() + " panel.")
                )
            )

    def analysis_controls(self):
        menu = self.menuBar().addMenu("File")
        menu.addAction("Open session…", self.open_session, "Ctrl+O")
        menu.addAction("Save session…", self.save_session, "Ctrl+S")
        g = self.group("Scientific views")
        for label, kinds in [
            ("T1 distribution", ["T1"]),
            ("T2 distribution", ["T2"]),
            ("Compare T1 and T2", ["T1", "T2"]),
        ]:
            b = QPushButton(label)
            b.clicked.connect(lambda checked=False, k=kinds: self.distributions(k))
            g.addWidget(b)
        b = QPushButton("Return to model")
        g.addWidget(b)
        b.clicked.connect(self.redraw)
        g = self.group("Contours and camera")
        for name, label, lo, hi, value in [
            ("levels", "Display levels", 3, 40, 12),
            ("threshold", "Raw cutoff (% of peak)", 1, 100, 50),
            ("elevation", "Elevation (°)", -90, 90, 32),
            ("azimuth", "Azimuth (°)", -360, 360, -132),
        ]:
            control = QDoubleSpinBox()
            control.setDecimals(0)
            control.setRange(lo, hi)
            control.setValue(value)
            control.setKeyboardTracking(False)
            setattr(self, name, control)
            g.addWidget(QLabel(label))
            g.addWidget(control)
            control.valueChanged.connect(
                self.redraw_if_model if name in ("levels", "threshold") else self.rotate
            )
        self.outline = QCheckBox("Outline raw cutoff")
        self.outline.toggled.connect(self.redraw_if_model)
        g.addWidget(self.outline)
        self.mass = QLabel()
        self.mass.setWordWrap(True)
        g.addWidget(self.mass)

    def rotate(self, *args):
        if self.fig3d.axes and hasattr(self.fig3d.axes[0], "view_init"):
            self.fig3d.axes[0].view_init(self.elevation.value(), self.azimuth.value())
            self.canvas3d.draw_idle()

    def distributions(self, kinds):
        if not all(k in self.spectra for k in kinds):
            return self.error("Import the requested 1D spectra first.")
        self.disable_selector()
        self.map_ax = None
        self.reset_chart()
        a, b = self.fig.subplots(2, 1, sharex=True)
        notes = []
        for k in kinds:
            v = self.spectra[k]
            x, y = v["time_ms"], v["incremental"]
            stats, peaks = summary(v)
            (line,) = a.semilogx(x, y, label=k)
            a.scatter(x[peaks], y[peaks], color=line.get_color())
            b.semilogx(x, v["cumulative"], label=k)
            notes.append(
                k
                + "   "
                + "   ".join(f"{key}: {val:.4g}" for key, val in stats.items())
            )
        for ax in (a, b):
            ax.grid(alpha=0.2)
            ax.legend()
        a.set(
            ylabel="Incremental fraction",
            title="GeoSpec 1D • dots mark interior peaks ≥5% peak prominence",
        )
        b.set(xlabel="Relaxation time (ms)", ylabel="Cumulative fraction")
        self.status.setText("\n".join(notes))
        self.canvas.draw_idle()

    settings = (
        "cmap",
        "viewstyle",
        "resolution",
        "smooth",
        "gamma",
        "vmin",
        "vmax",
        "levels",
        "threshold",
        "elevation",
        "azimuth",
        "outline",
        "cumulative",
        "phi_scale",
        "sdr_a",
        "sdr_m",
        "sdr_n",
        "target",
    )

    def save_session(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save analysis", "", "Session (*.json)"
        )
        if not path:
            return
        try:
            if self.vmin.value() >= self.vmax.value():
                raise ValueError("Adjust intensity limits before saving")
            settings = {}
            for name in self.settings:
                w = getattr(self, name)
                settings[name] = (
                    w.currentText()
                    if isinstance(w, QComboBox)
                    else w.isChecked()
                    if isinstance(w, QCheckBox)
                    else w.value()
                )
            data = dict(
                version=1,
                p2drm_options=self.p2_options,
                state=self.state.currentText(),
                study_source=self.source_mode.currentText(),
                reference_1D=REFERENCE,
                spectra=self.spectra,
                signals=self.signals,
                fits=list(self.fits),
                sources=self.sources,
                sample={k: w.text() for k, w in self.fields.items()},
                illustrative_method=self.method if self.joint is not None else None,
                regions=self.regions,
                settings=settings,
            )
            content = json.dumps(data, default=lambda a: a.tolist(), allow_nan=False)
            Path(path if path.lower().endswith(".json") else path + ".json").write_text(
                content, encoding="utf8"
            )
        except Exception as exc:
            self.error(str(exc))

    def open_session(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open analysis", "", "Session (*.json)"
        )
        if not path:
            return
        try:
            d = json.loads(Path(path).read_text(encoding="utf8"))
            if d["version"] != 1 or not set(d["spectra"]).union(d["signals"]) <= {
                "T1",
                "T2",
            }:
                raise ValueError("Unsupported session")
            spectra = {
                k: spectrum(
                    np.column_stack(
                        [
                            np.asarray(v[n], float)
                            for n in ("time_ms", "incremental", "cumulative")
                        ]
                    )
                )
                for k, v in d["spectra"].items()
            }
            signals = {
                k: signal_data(
                    np.column_stack(
                        [
                            np.asarray(v[n], float)
                            for n in ("time_ms", "real", "time_ms", "imag")
                        ]
                    )
                )
                for k, v in d["signals"].items()
            }
            fits = {
                k: fit_1d(k, signals[k]["time_ms"], signals[k]["real"])
                for k in d["fits"]
            }
            method = d["illustrative_method"]
            joint = (
                None
                if method is None
                else coupling(spectra["T1"], spectra["T2"], method)
            )
            regions = []
            for r in d["regions"]:
                names = ("t2_min_ms", "t2_max_ms", "t1_min_ms", "t1_max_ms")
                bounds = [float(r[n]) for n in names]
                if not np.isfinite(bounds).all() or min(bounds) <= 0:
                    raise ValueError("Invalid bounds")
                share, _ = region_fraction(
                    joint, spectra["T1"]["time_ms"], spectra["T2"]["time_ms"], bounds
                )
                regions.append(
                    dict(
                        zip(names, bounds),
                        region=len(regions) + 1,
                        model_share_percent=100 * share,
                        assumption=method,
                    )
                )
            sample = {k: str(d["sample"][k]) for k in self.fields}
            sources = d["sources"]
            fit_options = relaxation_view.options(d.get("p2drm_options", {}))
            settings = d["settings"]
            settings.setdefault("target", "porosity_pct")
            settings.setdefault("phi_scale", 1)
            settings.setdefault("sdr_a", 4)
            settings.setdefault("sdr_m", 4)
            settings.setdefault("sdr_n", 2)
            if not isinstance(sources, dict) or settings["vmin"] >= settings["vmax"]:
                raise ValueError("Invalid session")
            for name in self.settings:
                w = getattr(self, name)
                val = settings[name]
                if isinstance(w, QComboBox):
                    valid = isinstance(val, str) and w.findText(val) >= 0
                elif isinstance(w, QCheckBox):
                    valid = isinstance(val, bool)
                else:
                    valid = (
                        w.minimum() <= val <= w.maximum()
                        and round(val, w.decimals()) == val
                    )
                if not valid:
                    raise ValueError("Invalid setting " + name)
            self.disable_selector()
            self.map_ax = None
            self.spectra, self.signals, self.sources, self.fits = (
                spectra,
                signals,
                sources,
                fits,
            )
            self.p2_options = fit_options
            self.p2_result = None
            self.joint, self.method, self.regions = joint, method or "rank", regions
            self.state.setCurrentIndex(
                max(0, self.state.findText(str(d.get("state", ""))))
            )
            self.source_mode.setCurrentIndex(
                max(0, self.source_mode.findText(str(d.get("study_source", ""))))
            )
            self.pair.setCurrentIndex(METHODS.index(self.method))
            for k, w in self.fields.items():
                w.setText(sample[k])
            for name in self.settings:
                w = getattr(self, name)
                with QSignalBlocker(w):
                    setter = (
                        w.setCurrentText
                        if isinstance(w, QComboBox)
                        else w.setChecked
                        if isinstance(w, QCheckBox)
                        else w.setValue
                    )
                    setter(settings[name])
            self.refresh_result()
            self.region_label.setText(f"{len(regions)} restored regions")
            self.mass.clear()
            self.status.setText("Analysis restored • " + Path(path).name)
            self.fig3d.clear()
            if joint is not None:
                self.redraw()
            elif spectra:
                self.distributions(list(spectra))
            else:
                self.draw_welcome()
            if joint is None:
                self.draw_3d()
        except Exception as exc:
            self.error(str(exc))

    def setup_controls(self):
        g = self.group("GeoSpec import")
        for kind in ("T1", "T2"):
            b = QPushButton(f"Import {kind} porosity")
            g.addWidget(b)
            b.clicked.connect(
                lambda checked=False, k=kind: self.import_file(k, "porosity")
            )
            self.explain(b, "Files")
            b = QPushButton(f"Import {kind} signal")
            g.addWidget(b)
            b.clicked.connect(
                lambda checked=False, k=kind: self.import_file(k, "signal")
            )
            self.explain(b, "Files")
        g = self.group("Pseudo-2D • raw signals")
        self.p2button = QPushButton("Fit Williamson P2DRM")
        self.p2button.clicked.connect(self.fit_p2)
        self.hint(
            self.p2button,
            "Import both signed inversion recovery and CPMG signal files. Fit a dominant T1–T2 trace with a separate point component. "
            + p2drm.CITATION,
        )
        g.addWidget(self.p2button)
        ref = QLabel(
            f'<a href="{p2drm.DOI}">Williamson et al. (2016)</a> · <a href="{p2drm.CORRECTION}">Correction</a>'
        )
        ref.setOpenExternalLinks(True)
        ref.setWordWrap(True)
        g.addWidget(ref)
        g = self.group("Illustrative pairing")
        self.pair = QComboBox()
        self.pair.addItems(
            [
                "Equal-rank assumption",
                "Independent assumption",
                "50:50 rank + independent",
            ]
        )
        g.addWidget(self.pair)
        self.explain(self.pair, "Map")
        b = QPushButton("Generate model map")
        g.addWidget(b)
        b.clicked.connect(self.generate)
        self.explain(b, "Map")
        self.analysis_controls()
        self.study_controls()
        g = self.group("Chart controls")
        self.cmap = QComboBox()
        self.cmap.addItems(
            [
                "turbo",
                "magma",
                "inferno",
                "plasma",
                "viridis",
                "cividis",
                "Spectral_r",
                "RdYlBu_r",
            ]
        )
        self.cmap.setCurrentText("turbo")
        g.addWidget(QLabel("Gradient"))
        g.addWidget(self.cmap)
        self.viewstyle = QComboBox()
        self.viewstyle.addItems(
            ["Smooth heatmap + contours", "Smooth heatmap", "Contour map"]
        )
        g.addWidget(QLabel("Map rendering"))
        g.addWidget(self.viewstyle)
        self.smooth = QDoubleSpinBox()
        self.smooth.setRange(0, 3)
        self.smooth.setValue(0.8)
        self.smooth.setSingleStep(0.1)
        g.addWidget(QLabel("Display smoothing (visual only)"))
        g.addWidget(self.smooth)
        self.resolution = QComboBox()
        self.resolution.addItems(["2×", "3×", "4×"])
        self.resolution.setCurrentIndex(1)
        g.addWidget(QLabel("Display interpolation"))
        g.addWidget(self.resolution)
        self.gamma = QDoubleSpinBox()
        self.gamma.setRange(0.1, 5)
        self.gamma.setValue(1)
        self.gamma.setSingleStep(0.1)
        g.addWidget(QLabel("Gamma"))
        g.addWidget(self.gamma)
        self.vmin = QDoubleSpinBox()
        self.vmin.setRange(0, 0.99)
        self.vmin.setSingleStep(0.05)
        self.vmin.setValue(0)
        self.vmax = QDoubleSpinBox()
        self.vmax.setRange(0.01, 1)
        self.vmax.setSingleStep(0.05)
        self.vmax.setValue(1)
        g.addWidget(QLabel("Intensity minimum"))
        g.addWidget(self.vmin)
        g.addWidget(QLabel("Intensity maximum"))
        g.addWidget(self.vmax)
        for w in (
            self.cmap,
            self.gamma,
            self.vmin,
            self.vmax,
            self.viewstyle,
            self.smooth,
            self.resolution,
        ):
            self.explain(w, "Color")
            (
                w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged
            ).connect(self.redraw_if_model)
        self.cumulative = QCheckBox("Show cumulative curves")
        self.cumulative.setChecked(True)
        g.addWidget(self.cumulative)
        self.cumulative.toggled.connect(self.redraw_if_model)
        self.explain(self.cumulative, "Cumulative")
        g = self.group("3D model")
        self.show3d = QCheckBox("Show 3D model")
        self.show3d.setChecked(False)
        g.addWidget(self.show3d)
        self.explain(self.show3d, "3D")
        self.position = QComboBox()
        self.position.addItems(["Right", "Left", "Bottom", "Top", "Floating"])
        g.addWidget(self.position)
        self.explain(self.position, "3D")
        self.position.currentIndexChanged.connect(self.move_3d)
        self.show3d.toggled.connect(self.toggle_3d)
        g = self.group("Region selection")
        self.select = QCheckBox("Select region with mouse")
        g.addWidget(self.select)
        self.explain(self.select, "Region")
        self.select.toggled.connect(self.toggle_selector)
        b = QPushButton("Clear regions")
        g.addWidget(b)
        b.clicked.connect(self.clear_regions)
        self.region_label = QLabel("No region selected")
        self.region_label.setWordWrap(True)
        g.addWidget(self.region_label)
        g = self.group("Independent 1D analysis")
        for kind in ("T1", "T2"):
            b = QPushButton(f"Fit {kind} signal (1D-ILT)")
            g.addWidget(b)
            b.clicked.connect(lambda checked=False, k=kind: self.fit_signal(k))
        g = self.group("Data export")
        b = QPushButton("Export chart PNG (300 dpi)")
        g.addWidget(b)
        b.clicked.connect(self.export_png)
        b = QPushButton("Export 3D model PNG (300 dpi)")
        g.addWidget(b)
        b.clicked.connect(self.export_3d_png)
        b = QPushButton("Export ALL numerical data CSV")
        g.addWidget(b)
        b.clicked.connect(self.export_numbers)
        self.explain(b, "Export")
        self.sidebar.addStretch()

    def setup_docks(self):
        self.sampledock = QDockWidget("Sample information", self)
        self.sampledock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        widget = QWidget()
        form = QFormLayout(widget)
        self.fields = {}
        for key, default in [
            ("Sample ID", ""),
            ("Core ID", ""),
            ("Well", ""),
            ("Formation", ""),
            ("Depth (m)", ""),
            ("Lithology", ""),
            ("Porosity reference (%)", ""),
            ("Permeability (mD)", ""),
            ("Instrument frequency (MHz)", "2"),
            ("Temperature (°C)", ""),
            ("Measurement date", ""),
            ("Acquisition sequence", "T1 / T2 separate"),
        ]:
            edit = QLineEdit(default)
            self.fields[key] = edit
            form.addRow(key, edit)
            self.explain(edit, "Metadata")
        self.sampledock.setWidget(widget)
        self.addDockWidget(Qt.RightDockWidgetArea, self.sampledock)
        self.viewMenu().addAction(self.sampledock.toggleViewAction()) if hasattr(
            self, "viewMenu"
        ) else None
        self.dock3d = QDockWidget("3D illustrative model", self)
        self.dock3d.setAllowedAreas(Qt.AllDockWidgetAreas)
        self.fig3d = Figure(figsize=(5, 4), layout="constrained")
        self.canvas3d = FigureCanvasQTAgg(self.fig3d)
        self.canvas3d.mpl_connect("button_release_event", self.remember_angles)
        self.dock3d.setWidget(self.canvas3d)
        self.addDockWidget(Qt.RightDockWidgetArea, self.dock3d)
        self.tabifyDockWidget(self.sampledock, self.dock3d)
        self.dock3d.hide()
        self.resizeDocks([self.sampledock], [320], Qt.Horizontal)
        self.dock3d.visibilityChanged.connect(lambda on: self.draw_3d() if on else None)
        self.dock3d.visibilityChanged.connect(self.sync_3d_checkbox)
        menu = self.menuBar().addMenu("View")
        self.view_menu = menu
        menu.addAction(self.sampledock.toggleViewAction())
        menu.addAction(self.dock3d.toggleViewAction())

    def sync_3d_checkbox(self, visible):
        self.show3d.blockSignals(True)
        self.show3d.setChecked(bool(visible))
        self.show3d.blockSignals(False)

    def toggle_3d(self, on):
        self.dock3d.setVisible(on)
        if on:
            self.dock3d.raise_()

    def move_3d(self, *args):
        areas = [
            Qt.RightDockWidgetArea,
            Qt.LeftDockWidgetArea,
            Qt.BottomDockWidgetArea,
            Qt.TopDockWidgetArea,
        ]
        index = self.position.currentIndex()
        if index == 4:
            self.dock3d.setFloating(True)
        else:
            self.dock3d.setFloating(False)
            self.addDockWidget(areas[index], self.dock3d)
        if self.show3d.isChecked():
            self.dock3d.show()

    def import_file(self, kind, typ):
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Import GeoSpec {kind} {typ}",
            "",
            "GeoSpec data (*.csv *.txt *.dat *.ods);;All files (*)",
        )
        if not path:
            return
        try:
            v = read_porosity(path) if typ == "porosity" else read_signal(path)
            (self.spectra if typ == "porosity" else self.signals)[kind] = v
            self.sources[f"{kind}_{typ}"] = {
                "file_name": Path(path).name,
                "sha256": sha256(path),
            }
            if typ == "porosity":
                self.refresh_result()
                self.joint = None
                self.clear_regions()
                self.mass.clear()
                self.draw_3d()
            else:
                self.p2_result = None
                self.fits.pop(kind, None)
            self.map_ax = None
            self.disable_selector()
            self.reset_chart()
            ax = self.fig.add_subplot(111)
            if typ == "porosity":
                ax.semilogx(v["time_ms"], v["incremental"], color="#155e75")
                ax.set(xlabel=f"{kind} (ms)", ylabel="Incremental porosity fraction")
                self.status.setText(
                    f"{kind} porosity imported: {100 * v['cumulative'][-1]:.3f}% cumulative, {len(v['time_ms'])} bins"
                )
            else:
                ax.plot(v["time_ms"], v["real"], label="Real")
                ax.plot(v["time_ms"], v["imag"], label="Imaginary")
                ax.legend()
                ax.set(xlabel="Time (ms)", ylabel="Machine units")
                self.status.setText(
                    f"{kind} measured signal imported: {len(v['time_ms'])} points. Phase uncorrected."
                )
            ax.set_title(f"GeoSpec {kind} {typ}")
            self.canvas.draw_idle()
        except Exception as exc:
            self.error(str(exc))

    def fit_signal(self, kind):
        if kind not in self.signals:
            self.error(f"Import {kind} signal first.")
            return
        v = self.signals[kind]
        try:
            result = fit_1d(kind, v["time_ms"], v["real"])
            self.fits[kind] = result
            self.disable_selector()
            self.map_ax = None
            self.reset_chart()
            a = self.fig.add_subplot(121)
            b = self.fig.add_subplot(122)
            a.plot(
                result["time_ms"],
                result["measured_fit_channel"],
                ".",
                label="Measured (polarity adjusted if needed)",
            )
            a.plot(result["time_ms"], result["fitted"], label="Fitted")
            a.legend()
            a.set(
                xlabel="Time (ms)",
                ylabel="Machine units",
                title=f"{kind} decay/recovery fit",
            )
            b.semilogx(result["relaxation_ms"], result["amplitude"])
            b.set(
                xlabel=f"{kind} (ms)",
                ylabel="Amplitude (a.u.)",
                title="Exploratory 1D-ILT spectrum",
            )
            self.canvas.draw_idle()
            self.status.setText(
                f"{kind} fit relative residual {result['relative_residual']:.4g}; polarity reversed: {result['polarity_reversed']}. Validate phase and sequence."
            )
        except Exception as exc:
            self.error(str(exc))

    def generate(self):
        if not all(k in self.spectra for k in ("T1", "T2")):
            self.error("Import BOTH T1 and T2 porosity files.")
            return
        if self.vmin.value() >= self.vmax.value():
            return self.error("Adjust intensity limits first")
        self.fig3d.clear()
        self.method = METHODS[self.pair.currentIndex()]
        self.joint = coupling(self.spectra["T1"], self.spectra["T2"], self.method)
        self.regions = []
        self.region_label.setText("No region selected")
        self.redraw()
        self.status.setText(
            "ILLUSTRATIVE joint model, not measured 2D NMR. Region percentages are model-dependent."
        )

    def redraw_if_model(self, *args):
        if self.joint is not None and self.map_ax is not None:
            self.redraw()

    def display_grid(self):
        """Create a visually interpolated grid in log-relaxation space; never changes model/export values."""
        z = np.asarray(self.joint, float)
        factor = int(self.resolution.currentText().replace("×", ""))
        if factor > 1:
            z = zoom(
                z,
                [(factor * (n - 1) + 1) / n for n in z.shape],
                order=1,
                mode="nearest",
            )
        sigma = self.smooth.value()
        if sigma > 0:
            z = gaussian_filter(z, sigma=sigma * factor, mode="nearest")
        z = np.clip(z, 0, None)
        if z.max() > 0:
            z = z / z.max()

        def axis(kind, size):
            x = self.spectra[kind]["time_ms"]
            return 10 ** np.interp(
                np.linspace(0, len(x) - 1, size), np.arange(len(x)), np.log10(x)
            )

        xx = axis("T2", z.shape[1])
        yy = axis("T1", z.shape[0])
        return xx, yy, z

    def redraw(self):
        if self.joint is None:
            return
        if self.vmin.value() >= self.vmax.value():
            self.status.setText("Intensity maximum must exceed minimum.")
            return
        self.disable_selector()
        self.reset_chart()
        gs = self.fig.add_gridspec(
            2,
            2,
            width_ratios=[1.15, 4.5],
            height_ratios=[4.2, 1.2],
            wspace=0.08,
            hspace=0.08,
        )
        axleft = self.fig.add_subplot(gs[0, 0])
        self.map_ax = self.fig.add_subplot(gs[0, 1])
        axbottom = self.fig.add_subplot(gs[1, 1], sharex=self.map_ax)
        t1 = self.spectra["T1"]
        t2 = self.spectra["T2"]
        x = t2["time_ms"]
        y = t1["time_ms"]
        xx, yy, z = self.display_grid()
        norm = PowerNorm(
            gamma=self.gamma.value(), vmin=self.vmin.value(), vmax=self.vmax.value()
        )
        style = self.viewstyle.currentIndex()
        if style == 2:
            levels = np.linspace(
                self.vmin.value(), self.vmax.value(), int(self.levels.value())
            )
            cf = self.map_ax.contourf(
                xx,
                yy,
                z,
                levels=levels,
                cmap=self.cmap.currentText(),
                norm=norm,
                antialiased=True,
            )
            self.map_ax.contour(
                xx,
                yy,
                z,
                levels=levels[::2],
                colors="white",
                linewidths=0.45,
                alpha=0.38,
            )
            mappable = cf
        else:
            mappable = self.map_ax.pcolormesh(
                xx,
                yy,
                z,
                shading="gouraud",
                cmap=self.cmap.currentText(),
                norm=norm,
                rasterized=True,
            )
            if style == 0:
                levels = np.linspace(
                    max(self.vmin.value(), 0.05),
                    self.vmax.value(),
                    int(self.levels.value()),
                )
                if self.vmax.value() > max(self.vmin.value(), 0.05):
                    self.map_ax.contour(
                        xx,
                        yy,
                        z,
                        levels=levels,
                        colors="white",
                        linewidths=0.55,
                        alpha=0.45,
                    )
        share, mask = contour_mass(self.joint, self.threshold.value())
        self.mass.setText(
            f"At or above cutoff: {share:.3f}% modeled mass ({mask.sum()} bins)"
        )
        if self.outline.isChecked():
            # Trace the discrete mask along geometric bin edges.
            def edges(t):
                return np.r_[t[0], np.sqrt(t[:-1] * t[1:]), t[-1]]

            xe, ye = edges(x), edges(y)
            from matplotlib.collections import LineCollection

            rows, cols = np.where(
                np.diff(mask.astype(int), axis=0, prepend=0, append=0)
            )
            lines = [[(xe[c], ye[r]), (xe[c + 1], ye[r])] for r, c in zip(rows, cols)]
            rows, cols = np.where(
                np.diff(mask.astype(int), axis=1, prepend=0, append=0)
            )
            lines.extend(
                [(xe[c], ye[r]), (xe[c], ye[r + 1])] for r, c in zip(rows, cols)
            )
            self.map_ax.add_collection(
                LineCollection(
                    lines, color="cyan", linewidth=2, zorder=6, clip_on=False
                )
            )
        self.map_ax.set_xscale("log")
        self.map_ax.set_yscale("log")
        self.map_ax.set_ylabel("T1 relaxation time (ms)", fontsize=10)
        self.map_ax.set_title("T1–T2 model", fontsize=11, pad=6)
        self.map_ax.tick_params(labelbottom=False)
        self.map_ax.grid(which="major", color="white", alpha=0.12, lw=0.6)
        low = max(x.min(), y.min())
        high = min(x.max(), y.max())
        if low < high:
            self.map_ax.plot(
                [low, high], [low, high], ls="--", lw=0.9, color="white", alpha=0.65
            )
        axleft.fill_betweenx(y, 0, t1["incremental"], color="#38bdf8", alpha=0.26)
        axleft.semilogy(t1["incremental"], y, color="#0284c7", lw=1.8)
        axleft.set(xlabel="Incremental", ylabel="T1 (ms)")
        axleft.grid(alpha=0.18, which="both")
        axbottom.fill_between(x, 0, t2["incremental"], color="#38bdf8", alpha=0.26)
        axbottom.semilogx(x, t2["incremental"], color="#0284c7", lw=1.8)
        axbottom.set(xlabel="T2 relaxation time (ms)", ylabel="Incremental")
        axbottom.grid(alpha=0.18, which="both")
        if self.cumulative.isChecked():
            axlc = axleft.twiny()
            axlc.semilogy(t1["cumulative"], y, color="#f97316", lw=1.35, alpha=0.9)
            axlc.set_xlabel("Cumulative", color="#ea580c")
            axlc.tick_params(axis="x", colors="#ea580c", labelsize=8)
            axbc = axbottom.twinx()
            axbc.semilogx(x, t2["cumulative"], color="#f97316", lw=1.35, alpha=0.9)
            axbc.set_ylabel("Cumulative", color="#ea580c")
            axbc.tick_params(axis="y", colors="#ea580c", labelsize=8)
        axleft.set_ylim(self.map_ax.get_ylim())
        self.fig.colorbar(
            mappable,
            ax=self.map_ax,
            fraction=0.04,
            pad=0.025,
            label="Relative modeled intensity",
        )
        assumption = (
            "Equal-rank coupling"
            if self.method == "rank"
            else self.pair.itemText(METHODS.index(self.method))
        )
        self.fig.suptitle(
            "Illustrative model • no measured 2D data\n" + assumption,
            fontsize=11,
            fontweight="bold",
            color="#b45309",
        )
        for region in self.regions:
            self.draw_region(region)
        self.fig.set_facecolor("#fbfdff")
        self.canvas.draw_idle()
        if self.select.isChecked():
            self.toggle_selector(True)
        if self.show3d.isChecked():
            self.draw_3d()

    def remember_angles(self, event):
        if self.fig3d.axes and hasattr(self.fig3d.axes[0], "elev"):
            ax = self.fig3d.axes[0]
            with QSignalBlocker(self.elevation), QSignalBlocker(self.azimuth):
                self.elevation.setValue(ax.elev)
                self.azimuth.setValue(ax.azim)

    def draw_3d(self):
        self.fig3d.clear()
        if self.joint is None:
            ax = self.fig3d.add_subplot(111)
            ax.axis("off")
            ax.text(0.5, 0.5, "Generate model first", ha="center")
            self.canvas3d.draw_idle()
            return
        self.surface(self.fig3d, 100)
        self.canvas3d.draw_idle()

    def surface(self, figure, limit):
        ax = figure.add_subplot(111, projection="3d")
        xx, yy, z = self.display_grid()
        # Downsample the already-smoothed display surface for responsive interaction.
        ix, iy = [
            np.linspace(0, n - 1, min(n, limit), dtype=int) for n in (len(xx), len(yy))
        ]
        X, Y = np.meshgrid(np.log10(xx[ix]), np.log10(yy[iy]))
        Z = z[np.ix_(iy, ix)]
        surf = ax.plot_surface(
            X,
            Y,
            Z,
            cmap=self.cmap.currentText(),
            linewidth=0,
            antialiased=True,
            edgecolor="none",
            rstride=1,
            cstride=1,
            shade=True,
        )
        ax.set(
            xlabel="log10 T2 (ms)", ylabel="log10 T1 (ms)", zlabel="Relative intensity"
        )
        ax.set_title(
            f"Illustrative {self.method} model\nNo measured 2D data",
            fontsize=11,
            pad=12,
        )
        ax.view_init(self.elevation.value(), self.azimuth.value())
        ax.set_box_aspect((1.25, 1, 0.55), zoom=0.79)
        ax.grid(True, alpha=0.2)
        if figure is not self.fig3d:
            figure.colorbar(
                surf, ax=ax, shrink=0.62, pad=0.08, label="Relative intensity"
            )

    def disable_selector(self):
        if self.selector is not None:
            self.selector.disconnect_events()
            self.selector.set_active(False)
            self.selector = None

    def toggle_selector(self, on):
        self.disable_selector()
        if on and self.map_ax is not None and self.joint is not None:
            self.selector = RectangleSelector(
                self.map_ax,
                self.on_select,
                useblit=False,
                button=[1],
                minspanx=0,
                minspany=0,
                spancoords="data",
            )
            self.helptext.setPlainText(HELP["Region"])

    def chart_click(self, event):
        if event.inaxes is self.map_ax and not self.select.isChecked():
            self.helptext.setPlainText(HELP["Map"])

    def on_select(self, a, b):
        if any(v is None for v in (a.xdata, a.ydata, b.xdata, b.ydata)):
            return
        bounds = (a.xdata, b.xdata, a.ydata, b.ydata)
        if min(bounds) <= 0:
            return
        try:
            share, _ = region_fraction(
                self.joint,
                self.spectra["T1"]["time_ms"],
                self.spectra["T2"]["time_ms"],
                bounds,
            )
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        r = {
            "region": len(self.regions) + 1,
            "t2_min_ms": min(bounds[:2]),
            "t2_max_ms": max(bounds[:2]),
            "t1_min_ms": min(bounds[2:]),
            "t1_max_ms": max(bounds[2:]),
            "model_share_percent": 100 * share,
            "assumption": self.method,
        }
        self.regions.append(r)
        self.draw_region(r)
        self.canvas.draw_idle()
        self.region_label.setText(
            f"Region {r['region']}: {100 * share:.3f}% assumed joint mass; T2 {r['t2_min_ms']:.3g}–{r['t2_max_ms']:.3g} ms, T1 {r['t1_min_ms']:.3g}–{r['t1_max_ms']:.3g} ms"
        )

    def draw_region(self, r):
        x0 = r["t2_min_ms"]
        x1 = r["t2_max_ms"]
        y0 = r["t1_min_ms"]
        y1 = r["t1_max_ms"]
        self.map_ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="white",
                lw=1.8,
                zorder=10,
            )
        )
        self.map_ax.annotate(
            f"R{r['region']}: {r['model_share_percent']:.2f}%",
            (x0, y1),
            color="white",
            fontsize=9,
            bbox={"facecolor": "#222", "alpha": 0.7, "edgecolor": "none"},
        )

    def clear_regions(self):
        self.regions = []
        self.region_label.setText("No region selected")
        if self.joint is not None:
            self.redraw()

    def draw_welcome(self):
        self.reset_chart()
        ax = self.fig.add_subplot(111)
        ax.axis("off")
        ax.text(
            0.5,
            0.6,
            "LF-NMR Rock Core Analyzer v0.7",
            ha="center",
            fontsize=19,
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.45,
            "Import GeoSpec T1 and T2 porosity files to begin.\n2D pairing is illustrative, not an experimentally measured correlation.",
            ha="center",
            transform=ax.transAxes,
        )
        self.canvas.draw_idle()

    def export_png(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export chart", "", "PNG (*.png)")
        if path:
            self.fig.savefig(
                path if path.lower().endswith(".png") else path + ".png", dpi=300
            )

    def export_3d_png(self):
        if self.joint is None:
            self.error("Generate an illustrative model before exporting the 3D image.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export 3D model", "", "PNG (*.png)"
        )
        if path:
            figure = Figure(figsize=(9, 7), layout="constrained")
            self.surface(figure, 300)
            if self.fig3d.axes and hasattr(self.fig3d.axes[0], "elev"):
                ax = self.fig3d.axes[0]
                figure.axes[0].view_init(ax.elev, ax.azim, ax.roll)
            figure.savefig(
                path if path.lower().endswith(".png") else path + ".png", dpi=300
            )

    def export_numbers(self):
        if not self.spectra and not self.signals:
            self.error("Import data before exporting.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select export folder")
        if not folder:
            return
        out = Path(folder)
        if self.p2_result is not None:
            p2drm.export_fit(
                out,
                self.p2_result,
                {k: v for k, v in self.sources.items() if k.endswith("_signal")},
            )
        if self.spectra:
            preview = self.quick_row()
            preview["sample_id"] = self.fields["Sample ID"].text()
            self.write_csv(
                out / "exploratory_properties.csv", preview.keys(), [preview.values()]
            )
        if all(k in self.spectra for k in KINDS):
            row = descriptor(self.spectra)
            row.update(
                sample_id=self.fields["Sample ID"].text(),
                state=self.state.currentText(),
                source="GeoSpec distributions",
                reference_1D=REFERENCE,
            )
            self.write_csv(out / "bulk_1D_ratio.csv", row.keys(), [row.values()])
        for kind, vals in self.spectra.items():
            stats, peaks = summary(vals)
            self.write_csv(
                out / f"{kind}_statistics.csv", stats.keys(), [stats.values()]
            )
            self.write_csv(
                out / f"{kind}_peaks.csv",
                ["ms", "incremental_fraction"],
                zip(vals["time_ms"][peaks], vals["incremental"][peaks]),
            )
            self.write_csv(
                out / f"{kind}_porosity_original_numbers.csv",
                [
                    "relaxation_ms",
                    "incremental_porosity_fraction",
                    "cumulative_porosity_fraction",
                ],
                zip(vals["time_ms"], vals["incremental"], vals["cumulative"]),
            )
        for kind, vals in self.signals.items():
            self.write_csv(
                out / f"{kind}_signal_original_numbers.csv",
                ["time_ms", "real_machine_units", "imaginary_machine_units"],
                zip(vals["time_ms"], vals["real"], vals["imag"]),
            )
        for kind, fit in self.fits.items():
            self.write_csv(
                out / f"{kind}_exploratory_1D_ILT_spectrum.csv",
                ["relaxation_ms", "fitted_population_amplitude"],
                zip(fit["relaxation_ms"], fit["amplitude"]),
            )
            self.write_csv(
                out / f"{kind}_exploratory_1D_ILT_fit.csv",
                ["time_ms", "measured_phase_sign_adjusted", "fitted_machine_units"],
                zip(fit["time_ms"], fit["measured_fit_channel"], fit["fitted"]),
            )
        if self.joint is not None:
            share, mask = contour_mass(self.joint, self.threshold.value())
            self.write_csv(
                out / "model_contour.csv",
                [
                    "assumption",
                    "cutoff_percent_of_raw_peak",
                    "bins",
                    "model_share_percent",
                ],
                [[self.method, self.threshold.value(), mask.sum(), share]],
            )
            peak = self.joint.max()
            t1 = self.spectra["T1"]["time_ms"]
            t2 = self.spectra["T2"]["time_ms"]
            self.write_csv(
                out / "illustrative_joint_grid_NOT_MEASURED.csv",
                [
                    "T1_ms",
                    "T2_ms",
                    "assumed_normalized_joint_mass",
                    "relative_raw_intensity",
                ],
                (
                    (
                        float(t1[i]),
                        float(t2[k]),
                        float(self.joint[i, k]),
                        float(self.joint[i, k] / peak),
                    )
                    for i in range(len(t1))
                    for k in range(len(t2))
                ),
            )
        if self.regions:
            self.write_csv(
                out / "selected_regions_ASSUMED.csv",
                list(self.regions[0]),
                ([r[k] for k in self.regions[0]] for r in self.regions),
            )
        metadata = {
            "reference_1D": REFERENCE,
            "sample_state": self.state.currentText(),
            "sample": {k: v.text() for k, v in self.fields.items()},
            "source_files": self.sources,
            "measurement_type": "Independent 1D T1 and T2",
            "model_type": self.method if self.joint is not None else None,
            "exploratory_1d_fits": {
                k: {
                    "alpha": v["alpha"],
                    "polarity_reversed": v["polarity_reversed"],
                    "relative_residual": v["relative_residual"],
                    "solver_success": v["solver_success"],
                }
                for k, v in self.fits.items()
            },
            "scientific_warning": "Hypothetical coupling, NOT measured 2D T1-T2 correlation; region fractions are not physical fluid contents or absolute porosity.",
            "cumulative_axes": self.cumulative.isChecked(),
            "colormap": self.cmap.currentText(),
            "gamma": self.gamma.value(),
            "display_min": self.vmin.value(),
            "display_max": self.vmax.value(),
        }
        (out / "analysis_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.status.setText(f"Exported numeric CSV and metadata JSON to {folder}")

    @staticmethod
    def write_csv(path, headers, rows):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(headers)
            w.writerows(rows)

    def error(self, text):
        QMessageBox.warning(self, "LF-NMR Analyzer", text)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
