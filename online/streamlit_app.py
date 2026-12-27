"""Browser interface for LF-NMR Rock Core Analyzer v0.6.
Uses the existing, unmodified analysis.py numerical routines.
"""
import io
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter, zoom
import streamlit as st

from analysis import read_porosity, read_signal, coupling, region_fraction, fit_1d

st.set_page_config(page_title='LF-NMR Rock Core Analyzer', layout='wide')
st.title('LF-NMR Rock Core Analyzer | GeoSpec 2 MHz')
st.warning('ILLUSTRATIVE MODEL ONLY: separate 1D T1/T2 distributions cannot establish a measured 2D correlation.')


def load_uploaded(upload, reader):
    if upload is None:
        return None
    suffix = Path(upload.name).suffix or '.csv'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(upload.getvalue())
        name = tmp.name
    try:
        return reader(name)
    finally:
        Path(name).unlink(missing_ok=True)


def csv_bytes(headers, rows):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(headers)
    writer.writerows(rows)
    return out.getvalue().encode('utf-8-sig')


with st.sidebar:
    st.header('Import GeoSpec data')
    t1_file = st.file_uploader('T1 porosity spectrum', type=['csv', 'txt', 'dat', 'ods'], key='p1', help='Time (ms), incremental porosity, cumulative porosity')
    t2_file = st.file_uploader('T2 porosity spectrum', type=['csv', 'txt', 'dat', 'ods'], key='p2')
    s1_file = st.file_uploader('T1 signal (real + imaginary)', type=['csv', 'txt', 'dat'], key='s1')
    s2_file = st.file_uploader('T2 signal (real + imaginary)', type=['csv', 'txt', 'dat'], key='s2')
    st.header('Map controls')
    pairing = st.selectbox('Pairing assumption', ['Equal-rank', 'Independent'], help='Both are hypothetical couplings, not experimental correlation.')
    palette = st.selectbox('Gradient', ['turbo', 'viridis', 'plasma', 'inferno', 'jet', 'magma', 'cividis', 'coolwarm'])
    render = st.selectbox('Map rendering', ['Smooth heatmap + contours', 'Smooth heatmap', 'Contours only', 'Raw grid'])
    smoothing = st.slider('Display smoothing', 0.0, 3.0, 1.0, 0.1)
    interpolation = st.slider('Display interpolation', 1, 5, 3)
    contrast = st.slider('Color maximum (% of peak)', 10, 100, 100)
    cumulative = st.checkbox('Show cumulative porosity (secondary axes)', value=True)
    show_3d = st.checkbox('Show 3D model', value=False)
    three_pos = st.selectbox('3D position', ['Below', 'Above', 'Right', 'Left']) if show_3d else 'Below'
    st.header('Sample information')
    fields = ['Sample ID', 'Core ID', 'Well', 'Formation', 'Depth', 'Lithology', 'Measurement date', 'Temperature', 'Acquisition sequence']
    meta = {key: st.text_input(key, value='') for key in fields}
    meta['Instrument frequency (MHz)'] = st.number_input('Instrument frequency (MHz)', min_value=0.0, value=2.0)

try:
    t1 = load_uploaded(t1_file, read_porosity)
    t2 = load_uploaded(t2_file, read_porosity)
    s1 = load_uploaded(s1_file, read_signal)
    s2 = load_uploaded(s2_file, read_signal)
except Exception as exc:
    st.error(f'Import error: {exc}')
    st.stop()

for kind, signal in [('T1', s1), ('T2', s2)]:
    if signal is not None:
        with st.expander(f'{kind} signal and exploratory 1D-ILT', expanded=False):
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(signal['time_ms'], signal['real'], label='Real')
            ax.plot(signal['time_ms'], signal['imag'], label='Imaginary', alpha=.7)
            ax.set(xlabel='Time (ms)', ylabel='Signal (instrument units)')
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
            st.download_button(f'Download original {kind} signal CSV', csv_bytes(['time_ms','real','imag'], zip(signal['time_ms'],signal['real'],signal['imag'])), f'{kind.lower()}_signal.csv')
            if st.button(f'Fit {kind} signal (1D-ILT)', key=f'fit{kind}'):
                try:
                    st.session_state[f'fit{kind}'] = fit_1d(kind, signal['time_ms'], signal['real'])
                except Exception as exc:
                    st.error(str(exc))
            fit = st.session_state.get(f'fit{kind}')
            if fit is not None:
                st.caption(f"Relative residual: {fit['relative_residual']:.4g}; polarity reversed: {fit['polarity_reversed']}. Check acquisition sequence and receiver phase.")
                fig, axes = plt.subplots(1, 2, figsize=(10, 3))
                axes[0].plot(fit['time_ms'], fit['measured_fit_channel'], label='Measured')
                axes[0].plot(fit['time_ms'], fit['fitted'], label='Fit')
                axes[0].legend(); axes[0].set_xlabel('Time (ms)')
                axes[1].semilogx(fit['relaxation_ms'], fit['amplitude'])
                axes[1].set_xlabel(f'{kind} (ms)')
                st.pyplot(fig); plt.close(fig)
                st.download_button(f'Download {kind} fit CSV', csv_bytes(['time_ms','measured','fitted'], zip(fit['time_ms'],fit['measured_fit_channel'],fit['fitted'])), f'{kind.lower()}_fit.csv')

if t1 is None or t2 is None:
    st.info('Upload both processed GeoSpec T1 and T2 porosity spectra to display the illustrative map.')
    st.stop()

try:
    joint = coupling(t1, t2, 'rank' if pairing == 'Equal-rank' else 'independent')
except Exception as exc:
    st.error(str(exc)); st.stop()

x = t2['time_ms']; y = t1['time_ms']
raw = joint / max(joint.max(), 1e-30)
display = gaussian_filter(raw, smoothing) if smoothing else raw.copy()
if interpolation > 1:
    display = zoom(display, interpolation, order=1)
    xd = np.geomspace(x[0], x[-1], display.shape[1]); yd = np.geomspace(y[0], y[-1], display.shape[0])
else:
    xd, yd = x, y

st.subheader('Illustrative T1–T2 pairing (NOT measured 2D NMR)')

def map_figure():
    fig = plt.figure(figsize=(11, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 4], height_ratios=[4, 1.4])
    left = fig.add_subplot(gs[0, 0]); main = fig.add_subplot(gs[0, 1]); bottom = fig.add_subplot(gs[1, 1])
    left.semilogy(t1['incremental'], y, color='royalblue', label='Incremental T1')
    left.set(ylabel='T1 (ms)', xlabel='Incremental porosity')
    if cumulative:
        other = left.twiny(); other.plot(t1['cumulative'], y, color='orangered'); other.set_xlabel('Cumulative porosity', color='orangered')
    bottom.semilogx(x, t2['incremental'], color='royalblue')
    bottom.set(xlabel='T2 (ms)', ylabel='Incremental porosity')
    if cumulative:
        other = bottom.twinx(); other.plot(x, t2['cumulative'], color='orangered'); other.set_ylabel('Cumulative porosity', color='orangered')
    if render != 'Contours only':
        im = main.pcolormesh(xd, yd, display, shading='auto', cmap=palette, norm=Normalize(0, max(display.max()*contrast/100, 1e-12)))
        fig.colorbar(im, ax=main, label='Relative modeled intensity')
    if 'contours' in render.lower() or render == 'Contours only':
        main.contour(xd, yd, display, levels=7, colors='white' if render != 'Contours only' else 'black', linewidths=.55)
    main.set(xscale='log', yscale='log', xlabel='T2 (ms)', ylabel='T1 (ms)')
    main.set_title(f'{pairing} hypothetical coupling')
    return fig


def surface():
    import plotly.graph_objects as go
    return go.Figure(data=[go.Surface(x=np.log10(xd), y=np.log10(yd), z=display, colorscale=palette if palette != 'coolwarm' else 'RdBu')]).update_layout(
        title='Illustrative 3D surface', scene=dict(xaxis_title='log10 T2 (ms)', yaxis_title='log10 T1 (ms)', zaxis_title='Relative intensity'), height=550)

fig = map_figure()
if show_3d and three_pos in ('Left', 'Right'):
    cols = st.columns([1, 1])
    a, b = (cols[0], cols[1]) if three_pos == 'Left' else (cols[1], cols[0])
    with a: st.plotly_chart(surface(), use_container_width=True)
    with b: st.pyplot(fig, use_container_width=True)
else:
    if show_3d and three_pos == 'Above': st.plotly_chart(surface(), use_container_width=True)
    st.pyplot(fig, use_container_width=True)
    if show_3d and three_pos == 'Below': st.plotly_chart(surface(), use_container_width=True)

png = io.BytesIO(); fig.savefig(png, format='png', dpi=300, bbox_inches='tight'); plt.close(fig)
st.download_button('Export chart PNG (300 dpi)', png.getvalue(), 'illustrative_t1_t2_map.png', mime='image/png')

st.subheader('Region quantification')
st.caption('Enter rectangle limits in ms. Shares refer ONLY to the hypothetical joint model, not fluid content or measured 2D intensity.')
if 'regions' not in st.session_state: st.session_state.regions = []
with st.form('region_form'):
    c1,c2,c3,c4=st.columns(4)
    x0=c1.number_input('T2 minimum (ms)', min_value=0.000001, value=float(x[0]))
    x1=c2.number_input('T2 maximum (ms)', min_value=0.000001, value=float(x[-1]))
    y0=c3.number_input('T1 minimum (ms)', min_value=0.000001, value=float(y[0]))
    y1=c4.number_input('T1 maximum (ms)', min_value=0.000001, value=float(y[-1]))
    add=st.form_submit_button('Add region')
if add:
    try:
        share,_=region_fraction(joint,y,x,(x0,x1,y0,y1))
        st.session_state.regions.append((x0,x1,y0,y1,share))
    except Exception as exc: st.error(str(exc))
for i,r in enumerate(st.session_state.regions):
    c1,c2=st.columns([5,1]); c1.write(f'Region {i+1}: T2 {r[0]:.4g}–{r[1]:.4g} ms; T1 {r[2]:.4g}–{r[3]:.4g} ms; model share {r[4]:.2%}')
    if c2.button('Remove', key=f'remove{i}'):
        st.session_state.regions.pop(i); st.rerun()
if st.button('Clear all regions'): st.session_state.regions=[]; st.rerun()

st.subheader('Numerical exports')
for name, spec in [('T1', t1), ('T2', t2)]:
    st.download_button(f'Export original {name} porosity CSV', csv_bytes(['time_ms','incremental','cumulative'], zip(spec['time_ms'],spec['incremental'],spec['cumulative'])), f'{name.lower()}_porosity.csv')
st.download_button('Export raw hypothetical 2D grid CSV', csv_bytes(['T1_ms','T2_ms','joint_mass'], ((a,b,float(joint[i,k])) for i,a in enumerate(y) for k,b in enumerate(x))), 'illustrative_joint_grid.csv')
st.download_button('Export regions CSV', csv_bytes(['T2_min_ms','T2_max_ms','T1_min_ms','T1_max_ms','model_share'], st.session_state.regions), 'regions.csv')
st.download_button('Export sample information JSON', json.dumps({'metadata':meta,'pairing':pairing,'scientific_warning':'Hypothetical coupling, not measured 2D correlation'},indent=2).encode(), 'sample_metadata.json')
st.caption('Scientific caution: display smoothing and interpolation do not modify the exported numerical joint grid. Independent 1D total porosities are retained separately.')
