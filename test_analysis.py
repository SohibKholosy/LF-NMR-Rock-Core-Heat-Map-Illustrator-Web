"""Self-contained numerical regression tests for illustrative LF-NMR coupling."""
import numpy as np
import pytest
from analysis import coupling, region_fraction

@pytest.fixture
def spectra():
    t1={"time_ms":np.array([1.,10.,100.]),"incremental":np.array([2.,3.,5.])}
    t2={"time_ms":np.array([.5,5.,50.,500.]),"incremental":np.array([1.,2.,3.,4.])}
    return t1,t2

@pytest.mark.parametrize("method",["rank","independent"])
def test_joint_mass_and_marginals(spectra,method):
    t1,t2=spectra
    joint=coupling(t1,t2,method)
    assert np.isfinite(joint).all()
    assert (joint>=0).all()
    assert np.isclose(joint.sum(),1,atol=1e-7)
    assert np.allclose(joint.sum(axis=1),t1["incremental"]/sum(t1["incremental"]),atol=1e-5)
    assert np.allclose(joint.sum(axis=0),t2["incremental"]/sum(t2["incremental"]),atol=1e-5)

@pytest.mark.parametrize("method",["rank","independent"])
def test_region_full_and_empty(spectra,method):
    t1,t2=spectra
    joint=coupling(t1,t2,method)
    share,_=region_fraction(joint,t1["time_ms"],t2["time_ms"],(.1,1000.,.1,1000.))
    assert np.isclose(share,1)
    with pytest.raises(ValueError,match="No grid-cell"):
        region_fraction(joint,t1["time_ms"],t2["time_ms"],(600.,700.,600.,700.))

def test_independent_outer_product(spectra):
    t1,t2=spectra
    expected=np.outer(t1["incremental"]/10,t2["incremental"]/10)
    assert np.allclose(coupling(t1,t2,"independent"),expected)
