"""Desktop controls for the separate, signal-based Williamson model."""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

import p2drm


class FitThread(QThread):
    progress = Signal(int)

    def __init__(self, parent, signals, settings):
        super().__init__(parent)
        self.data = signals
        self.settings = settings
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = p2drm.fit(
                self.data,
                **self.settings,
                cancel=self.isInterruptionRequested,
                progress=self.progress.emit,
            )
        except Exception as exc:
            self.error = str(exc)


def options(saved):
    """Validate a portable set of controls before changing the active session."""
    model = saved.get("model", "A")
    repeats = saved.get("repeats", 0)
    bulk = saved.get("bulk")
    if (
        model not in ("A", "B")
        or type(repeats) is not int
        or repeats not in (0, 50, 200, 1000)
    ):
        raise ValueError("Invalid P2DRM settings")
    if bulk is not None and (len(bulk) != 2 or not 1e7 >= bulk[0] >= bulk[1] >= 0.001):
        raise ValueError("Check bulk T1 and T2 times.")
    return dict(model=model, repeats=repeats, bulk=bulk)


def draw(figure, result):
    meta, curve, channels = result
    p = meta["parameters"]
    figure.clear()
    gs = figure.add_gridspec(4, 2, width_ratios=[1.25, 1], height_ratios=[2, 1, 2, 1])
    ax = figure.add_subplot(gs[:, 0])
    x, y = curve["T2_ms"], curve["T1_ms"]
    mass = curve["bin_mass"]
    show = (mass.cumsum() / mass.sum() > 0.001) & (mass.cumsum() / mass.sum() < 0.999)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="T2 (ms)",
        ylabel="T1 (ms)",
        title="Dominant relationship",
    )
    dots = ax.scatter(x[show], y[show], c=100 * mass[show], cmap="viridis", s=16)
    ax.scatter(
        p["T2_point_ms"],
        p["T1_point_ms"],
        marker="D",
        color="#cf5620",
        s=46,
        label=f"Point mass {meta['point_mass']:.2%}",
    )
    low, high = ax.get_xlim()
    ax.plot(
        [low, high],
        [low, high],
        ls="--",
        color="gray",
        lw=1,
        label="T1 = T2",
        scaley=False,
        scalex=False,
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    figure.colorbar(
        dots,
        ax=ax,
        orientation="horizontal",
        pad=0.09,
        label="Modeled mass per log T2 bin (%)",
    )
    for i, (k, d) in enumerate(channels.items()):
        top = figure.add_subplot(gs[2 * i, 1])
        bottom = figure.add_subplot(gs[2 * i + 1, 1], sharex=top)
        t = d["time_ms"]
        if t[0] > 0:
            top.set_xscale("log")
        top.plot(t, d["real"], ".", ms=3, label="Measured real")
        top.plot(t, d["fitted"], lw=1.4, label="Fit", color="#cf5620")
        top.legend(fontsize=7)
        top.tick_params(labelbottom=False)
        top.set(
            title=f"{k} • relative residual {p[k + '_relative_residual']:.2%}",
            ylabel="Signal",
        )
        bottom.axhline(0, lw=0.7, color="gray")
        bottom.plot(t, d["residual"], ".", ms=3)
        bottom.set(xlabel="Acquisition time (ms)", ylabel="Residual")
    figure.suptitle(
        f"Pseudo-2D model {meta['model']} • separate 1D signals • no measured 2D correlation\nWilliamson et al. (2016) • doi:10.1016/j.jmr.2016.06.009",
        fontsize=11,
    )


class RelaxationView(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.host = parent
        self.setWindowTitle("Williamson P2DRM • separate T1 and T2 signals")
        self.resize(1080, 810)
        self.worker = None
        layout = QVBoxLayout(self)
        note = QLabel(
            "Use phase-corrected signed inversion recovery and CPMG data from the same core and state. Assumes one fluid and a dominant fast-diffusion relationship. The trace does not identify distinct fluids."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        row = QHBoxLayout()
        layout.addLayout(row)
        s = parent.p2_options
        self.model = QComboBox()
        self.model.addItems(p2drm.MODELS)
        self.model.setCurrentIndex(int(s["model"] == "B"))
        row.addWidget(self.model)
        self.fixed = QCheckBox("Use bulk times (ms)")
        self.fixed.setToolTip(
            "Leave off to fit K freely. Enable only with measured bulk times at matching field and temperature."
        )
        self.fixed.setChecked(s["bulk"] is not None)
        row.addWidget(self.fixed)
        self.times = []
        for i, k in enumerate(("T1", "T2")):
            w = QDoubleSpinBox()
            w.setDecimals(3)
            w.setRange(0.001, 1e7)
            w.setPrefix(k + " ")
            if s["bulk"]:
                w.setValue(s["bulk"][i])
            w.setEnabled(self.fixed.isChecked())
            self.fixed.toggled.connect(w.setEnabled)
            self.times.append(w)
            row.addWidget(w)
        self.repeats = QComboBox()
        self.repeats.addItems(["0", "50", "200", "1000"])
        self.repeats.setCurrentText(str(s["repeats"]))
        self.repeats.setToolTip(
            "Gaussian noise refits from estimated residual scatter. Larger counts take longer and do not capture model bias."
        )
        row.addWidget(QLabel("Noise refits"))
        row.addWidget(self.repeats)
        self.go = QPushButton("Fit signals")
        self.go.clicked.connect(self.start)
        row.addWidget(self.go)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.label)
        links = QLabel(
            f'Adapted from <a href="{p2drm.DOI}">Williamson et al., JMR 269 (2016), 186–195</a> • <a href="{p2drm.CORRECTION}">Corrigendum</a> • Export via the main numerical CSV button.'
        )
        links.setOpenExternalLinks(True)
        layout.addWidget(links)
        if parent.p2_result:
            self.present()
        else:
            self.figure.text(0.5, 0.55, "1/T1 = K + ε/T2", ha="center", fontsize=18)
            self.figure.text(
                0.5, 0.45, "Choose model A or B, then fit both 1D signals.", ha="center"
            )
            self.label.setText(
                "Both models include a distributed component and a separate point mass."
            )
        for widget in (self.model, self.repeats):
            widget.currentIndexChanged.connect(self.invalidate)
        for w in self.times:
            w.valueChanged.connect(self.invalidate)
        self.fixed.toggled.connect(self.invalidate)

    def invalidate(self, *args):
        self.host.p2_result = None
        self.figure.clear()
        self.canvas.draw_idle()
        self.label.setText("Settings changed. Fit again to update the trace.")

    def start(self):
        if self.worker:
            self.worker.requestInterruption()
            return
        bulk = [w.value() for w in self.times] if self.fixed.isChecked() else None
        try:
            settings = options(
                dict(
                    model="AB"[self.model.currentIndex()],
                    bulk=bulk,
                    repeats=int(self.repeats.currentText()),
                )
            )
            if bulk and bulk[1] == 0.001:
                raise ValueError("Enter the measured bulk times first.")
        except ValueError as exc:
            self.label.setText(str(exc))
            return
        self.host.p2_options = settings
        self.invalidate()
        self.worker = FitThread(self, self.host.signals, settings)
        self.worker.finished.connect(self.finish)
        self.worker.progress.connect(self.progress)
        for w in [self.fixed, *self.times, self.model, self.repeats]:
            w.setEnabled(False)
        self.go.setText("Cancel")
        self.label.setText("Fitting T2 distribution and T1 relationship…")
        self.worker.start()

    def progress(self, n):
        self.label.setText(f"Noise refit {n} / {self.repeats.currentText()}")

    def finish(self):
        job = self.worker
        self.worker = None
        self.go.setText("Fit signals")
        for w in [self.fixed, self.model, self.repeats]:
            w.setEnabled(True)
        for w in self.times:
            w.setEnabled(self.fixed.isChecked())
        job.deleteLater()
        if job.error:
            self.label.setText(job.error)
            return
        self.host.p2_result = job.result
        self.present()

    def present(self):
        result = self.host.p2_result
        meta = result[0]
        p = meta["parameters"]
        draw(self.figure, result)
        self.canvas.draw_idle()
        msg = f"K = {p['K_per_ms']:.5g} ms⁻¹    ε = {p['epsilon']:.5g}    Surface limit 1/ε = {p['surface_ratio_limit']:.5g}"
        if meta["noise_percentiles_95"]:
            lo, hi = meta["noise_percentiles_95"]["surface_ratio_limit"]
            msg += f"    95% noise interval for 1/ε: {lo:.4g}–{hi:.4g}"
        self.label.setText(" • ".join([msg, *meta["warnings"]]))

    def reject(self):
        if self.worker:
            self.worker.requestInterruption()
            self.label.setText("Cancelling. Close again when the fit stops.")
        else:
            super().reject()
