import numpy as np
from pathlib import Path
from analysis import read_porosity,read_signal,coupling,region_fraction

def test_export_formats():
    root=Path('/mnt/data')
    if not (root/'t1 porosity.csv').exists():return
    t1=read_porosity(root/'t1 porosity.csv');t2=read_porosity(root/'t2 porosity.csv')
    assert len(read_signal(root/'t1 signal.csv')['time_ms'])==30
    assert len(read_signal(root/'t2 signal.csv')['time_ms'])>2000
    for method in ('rank','independent'):
        j=coupling(t1,t2,method)
        assert np.all(j>=0)
        assert np.allclose(j.sum(axis=1),t1['incremental']/sum(t1['incremental']),atol=1e-5)
        assert np.allclose(j.sum(axis=0),t2['incremental']/sum(t2['incremental']),atol=1e-5)
        share,_=region_fraction(j,t1['time_ms'],t2['time_ms'],(.2,15,1,80))
        assert 0<=share<=1
