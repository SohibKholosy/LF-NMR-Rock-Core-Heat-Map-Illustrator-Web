"""LF-NMR Rock Core Analyzer v0.7 | GeoSpec-focused desktop application."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt, QEvent
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
    QFormLayout,QGroupBox,QPushButton,QComboBox,QCheckBox,QDoubleSpinBox,QLineEdit,
    QScrollArea,QDockWidget,QLabel,QTextEdit,QFileDialog,QMessageBox)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg,NavigationToolbar2QT
from matplotlib.widgets import RectangleSelector
from matplotlib.colors import PowerNorm
from scipy.ndimage import gaussian_filter, zoom
from matplotlib.patches import Rectangle
from analysis import read_porosity,read_signal,coupling,region_fraction,sha256,fit_1d

HELP={
 '3D':'Show or hide the 3D model. Drag its title bar to dock left, right, top or bottom; double-click the title bar to float it. Drag the mouse on the 3D plot to rotate.',
 'Cumulative':'Cumulative porosity is the running sum of measured incremental porosity. The red line has its own secondary axis. This is a 1D GeoSpec output, not a 2D-derived quantity.',
 'Map':'The map is a hypothetical coupling of separate 1D spectra, not measured 2D data. Equal-rank and independent pairing are alternative assumptions. Smooth display, contours and 3D surface are visual interpolation only; exported model numbers remain unsmoothed.',
 'Region':'Check Select region, then drag on the 2D map. Region percentage is normalized assumed joint probability, NOT calibrated fluid mass, porosity, oil or water fraction.',
 'Export':'Exports original imported numeric signals (real/imaginary), original 1D porosity distributions, a modeled joint grid, region results and a metadata/assumptions JSON. Source files remain unchanged.',
 'Color':'Gradient, gamma, intensity limits, interpolation and display smoothing affect appearance only. The numerical model, exported grid and selected-region calculations remain unchanged.',
 'Metadata':'Edit sample and core identifiers, well, formation, depth, lithology, instrument and experiment details. Metadata are included in the JSON export.',
 'Files':'GeoSpec signals: 4 columns (time ms, real, time ms, imaginary). Porosity: 3 columns (T1 or T2 ms, incremental fraction, cumulative fraction).',
}

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle('LF-NMR Rock Core Analyzer v0.6 | GeoSpec 2 MHz');self.resize(1650,980)
        self.spectra={};self.signals={};self.fits={};self.sources={};self.joint=None;self.regions=[];self.selector=None;self.map_ax=None;self.method='rank'
        self.fig=Figure(figsize=(9,7),layout='constrained');self.canvas=FigureCanvasQTAgg(self.fig)
        root=QWidget();self.setCentralWidget(root);row=QHBoxLayout(root)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(235);scroll.setMaximumWidth(300)
        sidebar=QWidget();self.sidebar=QVBoxLayout(sidebar);scroll.setWidget(sidebar);row.addWidget(scroll)
        main=QVBoxLayout();row.addLayout(main,1)
        self.status=QLabel('Import T1 and T2 porosity files. Model is illustrative, not measured 2D correlation.');self.status.setWordWrap(True);main.addWidget(self.status)
        self.toolbar=NavigationToolbar2QT(self.canvas,self);main.addWidget(self.toolbar);main.addWidget(self.canvas,1)
        self.helptext=QTextEdit();self.helptext.setReadOnly(True);self.helptext.setMaximumHeight(95)
        self.helptext.setPlainText('Hover or click a control for an explanation. Drag on the map after enabling Select region.');main.addWidget(self.helptext)
        self.setup_controls();self.setup_docks();self.canvas.mpl_connect('button_press_event',self.chart_click)
        self.draw_welcome()

    def group(self,name):
        box=QGroupBox(name);lay=QVBoxLayout(box);self.sidebar.addWidget(box);return lay
    def explain(self,w,key):
        w.setToolTip(HELP[key]);w.setProperty('help_key',key);w.installEventFilter(self)
    def eventFilter(self,obj,event):
        if event.type() in (QEvent.Enter,QEvent.MouseButtonPress,QEvent.FocusIn):
            key=obj.property('help_key')
            if key:self.helptext.setPlainText(HELP[key])
        return super().eventFilter(obj,event)
    def setup_controls(self):
        g=self.group('GeoSpec import')
        for kind in ('T1','T2'):
            b=QPushButton(f'Import {kind} porosity');g.addWidget(b);b.clicked.connect(lambda checked=False,k=kind:self.import_file(k,'porosity'));self.explain(b,'Files')
            b=QPushButton(f'Import {kind} signal');g.addWidget(b);b.clicked.connect(lambda checked=False,k=kind:self.import_file(k,'signal'));self.explain(b,'Files')
        g=self.group('Illustrative pairing')
        self.pair=QComboBox();self.pair.addItems(['Equal-rank assumption','Independent assumption']);g.addWidget(self.pair);self.explain(self.pair,'Map')
        b=QPushButton('Generate model map');g.addWidget(b);b.clicked.connect(self.generate);self.explain(b,'Map')
        g=self.group('Chart controls')
        self.cmap=QComboBox();self.cmap.addItems(['turbo','magma','inferno','plasma','viridis','cividis','Spectral_r','RdYlBu_r']);self.cmap.setCurrentText('turbo');g.addWidget(QLabel('Gradient'));g.addWidget(self.cmap)
        self.viewstyle=QComboBox();self.viewstyle.addItems(['Smooth heatmap + contours','Smooth heatmap','Contour map']);g.addWidget(QLabel('Map rendering'));g.addWidget(self.viewstyle)
        self.smooth=QDoubleSpinBox();self.smooth.setRange(0,3);self.smooth.setValue(0.8);self.smooth.setSingleStep(0.1);g.addWidget(QLabel('Display smoothing (visual only)'));g.addWidget(self.smooth)
        self.resolution=QComboBox();self.resolution.addItems(['2×','3×','4×']);self.resolution.setCurrentIndex(1);g.addWidget(QLabel('Display interpolation'));g.addWidget(self.resolution)
        self.viewstyle.currentIndexChanged.connect(self.redraw_if_model)
        self.smooth.valueChanged.connect(self.redraw_if_model)
        self.resolution.currentIndexChanged.connect(self.redraw_if_model)
        self.gamma=QDoubleSpinBox();self.gamma.setRange(.1,5);self.gamma.setValue(1);self.gamma.setSingleStep(.1);g.addWidget(QLabel('Gamma'));g.addWidget(self.gamma)
        self.vmin=QDoubleSpinBox();self.vmin.setRange(0,.99);self.vmin.setSingleStep(.05);self.vmin.setValue(0)
        self.vmax=QDoubleSpinBox();self.vmax.setRange(.01,1);self.vmax.setSingleStep(.05);self.vmax.setValue(1)
        g.addWidget(QLabel('Intensity minimum'));g.addWidget(self.vmin);g.addWidget(QLabel('Intensity maximum'));g.addWidget(self.vmax)
        for w in (self.cmap,self.gamma,self.vmin,self.vmax,self.viewstyle,self.smooth,self.resolution):
            self.explain(w,'Color')
            (w.currentIndexChanged if isinstance(w,QComboBox) else w.valueChanged).connect(self.redraw_if_model)
        self.cumulative=QCheckBox('Show cumulative porosity (secondary axes)');self.cumulative.setChecked(True);g.addWidget(self.cumulative)
        self.cumulative.toggled.connect(self.redraw_if_model);self.explain(self.cumulative,'Cumulative')
        g=self.group('3D model')
        self.show3d=QCheckBox('Show 3D model');self.show3d.setChecked(False);g.addWidget(self.show3d);self.explain(self.show3d,'3D')
        self.position=QComboBox();self.position.addItems(['Right','Left','Bottom','Top','Floating']);g.addWidget(self.position);self.explain(self.position,'3D')
        self.position.currentIndexChanged.connect(self.move_3d)
        self.show3d.toggled.connect(self.toggle_3d)
        g=self.group('Region selection')
        self.select=QCheckBox('Select region with mouse');g.addWidget(self.select);self.explain(self.select,'Region');self.select.toggled.connect(self.toggle_selector)
        b=QPushButton('Clear regions');g.addWidget(b);b.clicked.connect(self.clear_regions)
        self.region_label=QLabel('No region selected');self.region_label.setWordWrap(True);g.addWidget(self.region_label)
        g=self.group('Independent 1D analysis')
        for kind in ('T1','T2'):
            b=QPushButton(f'Fit {kind} signal (1D-ILT)');g.addWidget(b)
            b.clicked.connect(lambda checked=False,k=kind:self.fit_signal(k))
        g=self.group('Data export')
        b=QPushButton('Export chart PNG (300 dpi)');g.addWidget(b);b.clicked.connect(self.export_png)
        b=QPushButton('Export 3D model PNG (300 dpi)');g.addWidget(b);b.clicked.connect(self.export_3d_png)
        b=QPushButton('Export ALL numerical data CSV');g.addWidget(b);b.clicked.connect(self.export_numbers);self.explain(b,'Export')
        g=self.group('About')
        b=QPushButton('About LF-NMR Analyzer');g.addWidget(b);b.clicked.connect(self.show_about)
        self.sidebar.addStretch()

    def setup_docks(self):
        self.sampledock=QDockWidget('Sample information',self)
        self.sampledock.setAllowedAreas(Qt.LeftDockWidgetArea|Qt.RightDockWidgetArea)
        widget=QWidget();form=QFormLayout(widget);self.fields={}
        for key,default in [('Sample ID',''),('Core ID',''),('Well',''),('Formation',''),('Depth (m)',''),('Lithology',''),('Porosity reference (%)',''),('Permeability (mD)',''),('Instrument frequency (MHz)','2'),('Temperature (°C)',''),('Measurement date',''),('Acquisition sequence','T1 / T2 separate')]:
            edit=QLineEdit(default);self.fields[key]=edit;form.addRow(key,edit);self.explain(edit,'Metadata')
        self.sampledock.setWidget(widget);self.addDockWidget(Qt.RightDockWidgetArea,self.sampledock)
        self.viewMenu().addAction(self.sampledock.toggleViewAction()) if hasattr(self,'viewMenu') else None
        self.dock3d=QDockWidget('3D illustrative model | Drag title bar to move',self)
        self.dock3d.setAllowedAreas(Qt.AllDockWidgetAreas)
        self.fig3d=Figure(figsize=(5,4),layout='constrained');self.canvas3d=FigureCanvasQTAgg(self.fig3d)
        self.dock3d.setWidget(self.canvas3d);self.addDockWidget(Qt.RightDockWidgetArea,self.dock3d)
        self.dock3d.hide();self.dock3d.visibilityChanged.connect(self.sync_3d_checkbox)
        menu=self.menuBar().addMenu('View')
        menu.addAction(self.sampledock.toggleViewAction());menu.addAction(self.dock3d.toggleViewAction())
    def sync_3d_checkbox(self,visible):
        self.show3d.blockSignals(True);self.show3d.setChecked(bool(visible));self.show3d.blockSignals(False)
    def toggle_3d(self,on):
        self.dock3d.setVisible(on)
        if on:self.draw_3d()
    def move_3d(self,*args):
        areas=[Qt.RightDockWidgetArea,Qt.LeftDockWidgetArea,Qt.BottomDockWidgetArea,Qt.TopDockWidgetArea]
        index=self.position.currentIndex()
        if index==4:self.dock3d.setFloating(True)
        else:
            self.dock3d.setFloating(False);self.addDockWidget(areas[index],self.dock3d)
        if self.show3d.isChecked():self.dock3d.show()
    def import_file(self,kind,typ):
        path,_=QFileDialog.getOpenFileName(self,f'Import GeoSpec {kind} {typ}','','GeoSpec data (*.csv *.txt *.dat *.ods);;All files (*)')
        if not path:return
        try:
            v=read_porosity(path) if typ=='porosity' else read_signal(path)
            (self.spectra if typ=='porosity' else self.signals)[kind]=v
            self.sources[f'{kind}_{typ}']={'file_name':Path(path).name,'sha256':sha256(path)}
            self.joint=None;self.regions=[];self.map_ax=None;self.disable_selector()
            self.fig.clear();ax=self.fig.add_subplot(111)
            if typ=='porosity':
                ax.semilogx(v['time_ms'],v['incremental'],color='#155e75');ax.set(xlabel=f'{kind} (ms)',ylabel='Incremental porosity fraction')
                self.status.setText(f'{kind} porosity imported: {100*v["cumulative"][-1]:.3f}% cumulative, {len(v["time_ms"])} bins')
            else:
                ax.plot(v['time_ms'],v['real'],label='Real');ax.plot(v['time_ms'],v['imag'],label='Imaginary');ax.legend()
                ax.set(xlabel='Time (ms)',ylabel='Machine units');self.status.setText(f'{kind} measured signal imported: {len(v["time_ms"])} points. Phase uncorrected.')
            ax.set_title(f'GeoSpec {kind} {typ}');self.canvas.draw_idle()
        except Exception as exc:self.error(str(exc))
    def fit_signal(self,kind):
        if kind not in self.signals:self.error(f'Import {kind} signal first.');return
        v=self.signals[kind]
        try:
            result=fit_1d(kind,v['time_ms'],v['real']);self.fits[kind]=result
            self.disable_selector();self.map_ax=None;self.fig.clear()
            a=self.fig.add_subplot(121);b=self.fig.add_subplot(122)
            a.plot(result['time_ms'],result['measured_fit_channel'],'.',label='Measured (polarity adjusted if needed)')
            a.plot(result['time_ms'],result['fitted'],label='Fitted');a.legend()
            a.set(xlabel='Time (ms)',ylabel='Machine units',title=f'{kind} decay/recovery fit')
            b.semilogx(result['relaxation_ms'],result['amplitude'])
            b.set(xlabel=f'{kind} (ms)',ylabel='Amplitude (a.u.)',title='Exploratory 1D-ILT spectrum')
            self.canvas.draw_idle()
            self.status.setText(f'{kind} fit relative residual {result["relative_residual"]:.4g}; polarity reversed: {result["polarity_reversed"]}. Validate phase and sequence.')
        except Exception as exc:self.error(str(exc))

    def generate(self):
        if not all(k in self.spectra for k in ('T1','T2')):self.error('Import BOTH T1 and T2 porosity files.');return
        self.method='rank' if self.pair.currentIndex()==0 else 'independent'
        self.joint=coupling(self.spectra['T1'],self.spectra['T2'],self.method)
        self.regions=[];self.region_label.setText('No region selected');self.redraw()
        self.status.setText('ILLUSTRATIVE joint model, not measured 2D NMR. Region percentages are model-dependent.')
    def redraw_if_model(self,*args):
        if self.joint is not None:self.redraw()
    def display_grid(self):
        """Create a visually interpolated grid in log-relaxation space; never changes model/export values."""
        z=np.asarray(self.joint,float)
        factor=int(self.resolution.currentText().replace('×',''))
        if factor>1:
            z=zoom(z,(factor,factor),order=3,mode='nearest')
        sigma=self.smooth.value()
        if sigma>0:
            z=gaussian_filter(z,sigma=sigma*factor,mode='nearest')
        z=np.clip(z,0,None)
        if z.max()>0:z=z/z.max()
        x0,x1=np.log10(self.spectra['T2']['time_ms'][0]),np.log10(self.spectra['T2']['time_ms'][-1])
        y0,y1=np.log10(self.spectra['T1']['time_ms'][0]),np.log10(self.spectra['T1']['time_ms'][-1])
        xx=np.geomspace(10**x0,10**x1,z.shape[1])
        yy=np.geomspace(10**y0,10**y1,z.shape[0])
        return xx,yy,z

    def redraw(self):
        if self.joint is None:return
        if self.vmin.value()>=self.vmax.value():self.status.setText('Intensity maximum must exceed minimum.');return
        self.disable_selector();self.fig.clear()
        gs=self.fig.add_gridspec(2,2,width_ratios=[1.15,4.5],height_ratios=[4.2,1.2],wspace=.08,hspace=.08)
        axleft=self.fig.add_subplot(gs[0,0]);self.map_ax=self.fig.add_subplot(gs[0,1]);axbottom=self.fig.add_subplot(gs[1,1],sharex=self.map_ax)
        t1=self.spectra['T1'];t2=self.spectra['T2'];x=t2['time_ms'];y=t1['time_ms']
        xx,yy,z=self.display_grid()
        norm=PowerNorm(gamma=self.gamma.value(),vmin=self.vmin.value(),vmax=self.vmax.value())
        style=self.viewstyle.currentIndex()
        if style==2:
            levels=np.linspace(self.vmin.value(),self.vmax.value(),18)
            cf=self.map_ax.contourf(xx,yy,z,levels=levels,cmap=self.cmap.currentText(),norm=norm,antialiased=True)
            self.map_ax.contour(xx,yy,z,levels=levels[::2],colors='white',linewidths=.45,alpha=.38)
            mappable=cf
        else:
            mappable=self.map_ax.pcolormesh(xx,yy,z,shading='gouraud',cmap=self.cmap.currentText(),norm=norm,rasterized=True)
            if style==0:
                levels=np.linspace(max(self.vmin.value(),.05),self.vmax.value(),9)
                if self.vmax.value()>max(self.vmin.value(),.05):
                    self.map_ax.contour(xx,yy,z,levels=levels,colors='white',linewidths=.55,alpha=.45)
        self.map_ax.set_xscale('log');self.map_ax.set_yscale('log')
        self.map_ax.set_ylabel('T1 relaxation time (ms)',fontsize=10)
        self.map_ax.set_title('Illustrative T1–T2 joint distribution',fontsize=13,pad=10)
        self.map_ax.tick_params(labelbottom=False)
        self.map_ax.grid(which='major',color='white',alpha=.12,lw=.6)
        low=max(x.min(),y.min());high=min(x.max(),y.max())
        if low<high:self.map_ax.plot([low,high],[low,high],ls='--',lw=.9,color='white',alpha=.65)
        axleft.fill_betweenx(y,0,t1['incremental'],color='#38bdf8',alpha=.26)
        axleft.semilogy(t1['incremental'],y,color='#0284c7',lw=1.8)
        axleft.set(xlabel='Incremental',ylabel='T1 (ms)');axleft.grid(alpha=.18,which='both')
        axbottom.fill_between(x,0,t2['incremental'],color='#38bdf8',alpha=.26)
        axbottom.semilogx(x,t2['incremental'],color='#0284c7',lw=1.8)
        axbottom.set(xlabel='T2 relaxation time (ms)',ylabel='Incremental');axbottom.grid(alpha=.18,which='both')
        if self.cumulative.isChecked():
            axlc=axleft.twiny();axlc.semilogy(t1['cumulative'],y,color='#f97316',lw=1.35,alpha=.9)
            axlc.set_xlabel('Cumulative',color='#ea580c');axlc.tick_params(axis='x',colors='#ea580c',labelsize=8)
            axbc=axbottom.twinx();axbc.semilogx(x,t2['cumulative'],color='#f97316',lw=1.35,alpha=.9)
            axbc.set_ylabel('Cumulative',color='#ea580c');axbc.tick_params(axis='y',colors='#ea580c',labelsize=8)
        self.fig.colorbar(mappable,ax=self.map_ax,fraction=.04,pad=.025,label='Relative modeled intensity')
        assumption='Equal-rank coupling' if self.method=='rank' else 'Independent coupling'
        self.fig.suptitle('ILLUSTRATIVE MODEL — NOT AN EXPERIMENTAL 2D T1–T2 MEASUREMENT\n'+assumption,
                          fontsize=11,fontweight='bold',color='#b45309')
        for region in self.regions:self.draw_region(region)
        self.fig.set_facecolor('#fbfdff')
        self.canvas.draw_idle()
        if self.select.isChecked():self.toggle_selector(True)
        if self.show3d.isChecked():self.draw_3d()

    def draw_3d(self):
        self.fig3d.clear()
        if self.joint is None:
            ax=self.fig3d.add_subplot(111);ax.axis('off');ax.text(.5,.5,'Generate model first',ha='center');self.canvas3d.draw_idle();return
        ax=self.fig3d.add_subplot(111,projection='3d')
        xx,yy,z=self.display_grid()
        # Downsample the already-smoothed display surface for responsive interaction.
        step=max(1,int(max(z.shape)/100))
        X,Y=np.meshgrid(np.log10(xx[::step]),np.log10(yy[::step]))
        Z=z[::step,::step]
        surf=ax.plot_surface(X,Y,Z,cmap=self.cmap.currentText(),linewidth=0,
            antialiased=True,edgecolor='none',rstride=1,cstride=1,shade=True)
        ax.set(xlabel='log10 T2 (ms)',ylabel='log10 T1 (ms)',zlabel='Relative intensity')
        ax.set_title('Smoothed illustrative surface',fontsize=11,pad=12)
        ax.view_init(elev=32,azim=-132)
        ax.set_box_aspect((1.25,1,0.55))
        ax.grid(True,alpha=.2)
        self.fig3d.colorbar(surf,ax=ax,shrink=.62,pad=.08,label='Relative intensity')
        self.canvas3d.draw_idle()
    def disable_selector(self):
        if self.selector is not None:self.selector.set_active(False);self.selector=None
    def toggle_selector(self,on):
        self.disable_selector()
        if on and self.map_ax is not None and self.joint is not None:
            self.selector=RectangleSelector(self.map_ax,self.on_select,useblit=False,button=[1],minspanx=0,minspany=0,spancoords='data')
            self.helptext.setPlainText(HELP['Region'])
    def chart_click(self,event):
        if event.inaxes is self.map_ax and not self.select.isChecked():self.helptext.setPlainText(HELP['Map'])
    def on_select(self,a,b):
        if any(v is None for v in (a.xdata,a.ydata,b.xdata,b.ydata)):return
        bounds=(a.xdata,b.xdata,a.ydata,b.ydata)
        if min(bounds)<=0:return
        try:share,_=region_fraction(self.joint,self.spectra['T1']['time_ms'],self.spectra['T2']['time_ms'],bounds)
        except ValueError as exc:self.status.setText(str(exc));return
        r={'region':len(self.regions)+1,'t2_min_ms':min(bounds[:2]),'t2_max_ms':max(bounds[:2]),
           't1_min_ms':min(bounds[2:]),'t1_max_ms':max(bounds[2:]),'model_share_percent':100*share,'assumption':self.method}
        self.regions.append(r);self.draw_region(r);self.canvas.draw_idle()
        self.region_label.setText(f'Region {r["region"]}: {100*share:.3f}% assumed joint mass; T2 {r["t2_min_ms"]:.3g}–{r["t2_max_ms"]:.3g} ms, T1 {r["t1_min_ms"]:.3g}–{r["t1_max_ms"]:.3g} ms')
    def draw_region(self,r):
        x0=r['t2_min_ms'];x1=r['t2_max_ms'];y0=r['t1_min_ms'];y1=r['t1_max_ms']
        self.map_ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='white',lw=1.8,zorder=10))
        self.map_ax.annotate(f'R{r["region"]}: {r["model_share_percent"]:.2f}%',(x0,y1),color='white',fontsize=9,
            bbox={'facecolor':'#222','alpha':.7,'edgecolor':'none'})
    def clear_regions(self):
        self.regions=[];self.region_label.setText('No region selected')
        if self.joint is not None:self.redraw()
    def draw_welcome(self):
        self.fig.clear();ax=self.fig.add_subplot(111);ax.axis('off')
        ax.text(.5,.6,'LF-NMR Rock Core Analyzer v0.6',ha='center',fontsize=19,transform=ax.transAxes)
        ax.text(.5,.45,'Import GeoSpec T1 and T2 porosity files to begin.\n2D pairing is illustrative, not an experimentally measured correlation.',ha='center',transform=ax.transAxes)
        self.canvas.draw_idle()
    def export_png(self):
        path,_=QFileDialog.getSaveFileName(self,'Export chart','','PNG (*.png)')
        if path:self.fig.savefig(path if path.lower().endswith('.png') else path+'.png',dpi=300)
    def export_3d_png(self):
        if self.joint is None:
            self.error('Generate an illustrative model before exporting the 3D image.');return
        self.draw_3d()
        path,_=QFileDialog.getSaveFileName(self,'Export 3D model','','PNG (*.png)')
        if path:self.fig3d.savefig(path if path.lower().endswith('.png') else path+'.png',dpi=300)
    def show_about(self):
        QMessageBox.about(self,'About LF-NMR Rock Core Analyzer',
            'LF-NMR Rock Core Analyzer v0.7\nCreator: Skal Bench / Sohaib\n\n'
            'Scientific notice: maps paired from independent 1D T1 and T2 spectra '
            'are illustrative models, not measured 2D correlations. '
            'Region shares describe assumed model probability, not calibrated porosity or fluid content.')
    def export_numbers(self):
        if not self.spectra and not self.signals:self.error('Import data before exporting.');return
        folder=QFileDialog.getExistingDirectory(self,'Select export folder')
        if not folder:return
        out=Path(folder)
        for kind,vals in self.spectra.items():
            self.write_csv(out/f'{kind}_porosity_original_numbers.csv',
                ['relaxation_ms','incremental_porosity_fraction','cumulative_porosity_fraction'],
                zip(vals['time_ms'],vals['incremental'],vals['cumulative']))
        for kind,vals in self.signals.items():
            self.write_csv(out/f'{kind}_signal_original_numbers.csv',
                ['time_ms','real_machine_units','imaginary_machine_units'],zip(vals['time_ms'],vals['real'],vals['imag']))
        for kind,fit in self.fits.items():
            self.write_csv(out/f'{kind}_exploratory_1D_ILT_spectrum.csv',
                ['relaxation_ms','fitted_population_amplitude'],zip(fit['relaxation_ms'],fit['amplitude']))
            self.write_csv(out/f'{kind}_exploratory_1D_ILT_fit.csv',
                ['time_ms','measured_phase_sign_adjusted','fitted_machine_units'],
                zip(fit['time_ms'],fit['measured_fit_channel'],fit['fitted']))
        if self.joint is not None:
            t1=self.spectra['T1']['time_ms'];t2=self.spectra['T2']['time_ms']
            self.write_csv(out/'illustrative_joint_grid_NOT_MEASURED.csv',
                ['T1_ms','T2_ms','assumed_normalized_joint_mass','relative_display_intensity'],
                ((float(t1[i]),float(t2[k]),float(self.joint[i,k]),float(self.joint[i,k]/self.joint.max()))
                 for i in range(len(t1)) for k in range(len(t2))))
        if self.regions:self.write_csv(out/'selected_regions_ASSUMED.csv',list(self.regions[0]),([r[k] for k in self.regions[0]] for r in self.regions))
        metadata={'sample':{k:v.text() for k,v in self.fields.items()},'source_files':self.sources,
            'measurement_type':'Independent 1D T1 and T2',
            'model_type':self.method if self.joint is not None else None,
            'exploratory_1d_fits':{k:{'alpha':v['alpha'],'polarity_reversed':v['polarity_reversed'],'relative_residual':v['relative_residual'],'solver_success':v['solver_success']} for k,v in self.fits.items()},
            'scientific_warning':'Hypothetical coupling, NOT measured 2D T1-T2 correlation; region fractions are not physical fluid contents or absolute porosity.',
            'cumulative_axes':self.cumulative.isChecked(), 'colormap':self.cmap.currentText(),
            'gamma':self.gamma.value(),'display_min':self.vmin.value(),'display_max':self.vmax.value()}
        (out/'analysis_metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
        self.status.setText(f'Exported numeric CSV and metadata JSON to {folder}')
    @staticmethod
    def write_csv(path,headers,rows):
        with open(path,'w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(headers);w.writerows(rows)
    def error(self,text):QMessageBox.warning(self,'LF-NMR Analyzer',text)

if __name__=='__main__':
    app=QApplication(sys.argv);window=MainWindow();window.show();sys.exit(app.exec())
