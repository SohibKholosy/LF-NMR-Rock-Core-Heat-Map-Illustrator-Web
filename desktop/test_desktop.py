import csv
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from analysis import read_porosity, read_signal, summary
from app import MainWindow, QApplication, QFileDialog


def test_imports(tmp_path):
    f = tmp_path / "data.csv"
    f.write_text('header\n"1\t3\t1\t0"\n"2\t2\t2\t0"\n"3\t1\t3\t0"')
    assert read_signal(f)["real"].tolist() == [3, 2, 1]
    f.write_text("1,1,1\n2,1,2\n3,1,4")
    with pytest.raises(ValueError, match="Cumulative"):
        read_porosity(f)


def test_ods(tmp_path):
    from odf.opendocument import OpenDocumentSpreadsheet
    from odf.table import Table, TableCell, TableRow
    from odf.text import P

    doc = OpenDocumentSpreadsheet()
    table = Table(name="data")
    doc.spreadsheet.addElement(table)
    for values in [(1, 1, 1), (2, 3, 4), (5, 1, 5)]:
        row = TableRow()
        table.addElement(row)
        for n in values:
            cell = TableCell()
            cell.addElement(P(text=str(n)))
            row.addElement(cell)
    f = tmp_path / "test.ods"
    doc.save(str(f))
    stats, peaks = summary(read_porosity(f))
    assert peaks.tolist() == [1]
    assert stats["mean_ms"] == pytest.approx(2.4)


def test_desktop(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.error = pytest.fail
    w.show()
    qt.processEvents()
    f = tmp_path / "input.csv"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(f), ""))
    for k in ["T1", "T2"]:
        f.write_text("1,.01,.01\n3,.03,.04\n100,.01,.05")
        w.import_file(k, "porosity")
    f.write_text("1,3,1,0\n2,2,2,0\n3,1,3,0")
    w.import_file("T2", "signal")
    w.fit_signal("T2")
    assert w.fits["T2"]["solver_success"]
    w.distributions(["T1", "T2"])
    w.canvas.draw()
    w.fields["Sample ID"].setText("Core A")
    from PySide6.QtCore import QEvent

    qt.sendEvent(w.threshold, QEvent(QEvent.FocusIn))
    assert "raw grid" in w.helptext.toPlainText()
    assert "5%" in w.result.text()
    w.target.setCurrentText("permeability_mD")
    assert "mD" in w.result.text()
    w.sdr_m.setValue(3)
    assert "Adjusted" in w.result.text()
    w.sdr_n.setValue(1.5)
    w.sdr_a.setValue(2)
    w.phi_scale.setValue(0.9)
    w.target.setCurrentText("USBM")
    assert "Requires" in w.result.text()
    w.target.setCurrentText("permeability_mD")
    w.state.setCurrentIndex(1)
    f = tmp_path / "study.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(f), ""))
    w.core_view(True)
    w.canvas.draw()
    assert "10.1038/s41598-024-75945-6" in f.read_text()
    w.generate()
    for style in [1, 2, 0]:
        w.viewstyle.setCurrentIndex(style)
        w.canvas.draw()
    raw = w.joint.copy()
    w.smooth.setValue(2)
    w.cmap.setCurrentText("viridis")
    w.outline.setChecked(True)
    w.select.setChecked(True)
    w.on_select(SimpleNamespace(xdata=2, ydata=2), SimpleNamespace(xdata=5, ydata=5))
    qt.processEvents()
    np.testing.assert_array_equal(w.joint, raw)
    assert w.map_ax.get_xscale() == w.map_ax.get_yscale() == "log"
    assert w.display_grid()[0][3] == pytest.approx(3)
    assert w.regions[0]["model_share_percent"] == pytest.approx(60)
    f = tmp_path / "session.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(f), ""))
    w.save_session()
    w.clear_regions()
    w.fields["Sample ID"].clear()
    w.reset_sdr.click()
    assert not w.adjusted()
    assert "Adjusted" not in w.result.text()
    w.state.setCurrentIndex(0)
    w.open_session()
    assert w.state.currentIndex() == 1
    assert w.sdr_a.value() == 2
    assert w.sdr_m.value() == 3
    assert w.sdr_n.value() == 1.5
    assert w.phi_scale.value() == 0.9
    assert "Adjusted" in w.result.text()
    assert w.fields["Sample ID"].text() == "Core A"
    assert w.regions[0]["model_share_percent"] == pytest.approx(60)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path))
    w.export_numbers()
    with (tmp_path / "exploratory_properties.csv").open(encoding="utf-8-sig") as fh:
        exported = next(csv.DictReader(fh))
    assert float(exported["SDR_m"]) == 3
    assert float(exported["SDR_n"]) == 1.5
    assert float(exported["scenario_SDR_mD"]) != float(exported["baseline_SDR_mD"])
    old = json.loads(f.read_text(encoding="utf-8"))
    del old["settings"]["sdr_m"], old["settings"]["sdr_n"]
    f.write_text(json.dumps(old))
    w.open_session()
    assert (w.sdr_a.value(), w.sdr_m.value(), w.sdr_n.value()) == (2, 4, 2)
    assert (
        json.loads((tmp_path / "analysis_metadata.json").read_text())["model_type"]
        == "rank"
    )
    assert float(
        (tmp_path / "model_contour.csv").read_text().splitlines()[1].split(",")[-1]
    ) == pytest.approx(60)
    w.show3d.setChecked(True)
    w.azimuth.setValue(45)
    qt.processEvents()
    assert w.fig3d.axes[0].azim == 45
    w.grab().save(str(tmp_path / "window.png"))
    for export in [w.export_png, w.export_3d_png]:
        f = tmp_path / (export.__name__ + ".png")
        export()
        with Image.open(f) as im:
            assert im.info["dpi"][0] == pytest.approx(300, abs=0.1)
    assert w.fits["T2"]["solver_success"]
    f = tmp_path / "invalid.json"
    f.write_text('{"version":99}')
    errors = []
    w.error = errors.append
    w.open_session()
    assert errors and w.fields["Sample ID"].text() == "Core A"
    w.close()


def test_pseudo_view(tmp_path, monkeypatch):
    from PySide6.QtCore import QEventLoop, QTimer

    from relaxation_view import RelaxationView
    from test_p2drm import signals

    qt = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.signals = signals("B")
    dialog = RelaxationView(w)
    dialog.model.setCurrentIndex(1)
    dialog.show()
    dialog.go.click()
    wait = QEventLoop()
    dialog.worker.finished.connect(wait.quit)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(dialog.worker.requestInterruption)
    guard.start(60000)
    wait.exec()
    guard.stop()
    qt.processEvents()
    assert w.p2_result is not None, dialog.label.text()
    dialog.canvas.draw()
    dialog.grab().save(str(tmp_path / "p2.png"))
    assert "0.32" in dialog.label.text()
    dialog.close()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path))
    w.export_numbers()
    assert (tmp_path / "P2DRM_trace.csv").exists()
    path = tmp_path / "test.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    w.save_session()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    w.open_session()
    assert w.p2_options["model"] == "B"
    assert w.p2_result is None
    w.close()
