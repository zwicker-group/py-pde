"""
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

import pickle

import numpy as np
import pytest

from pde.grids import coordinates

COORDINATES = [
    coordinates.CartesianCoordinates(1),
    coordinates.CartesianCoordinates(2),
    coordinates.CartesianCoordinates(3),
    coordinates.PolarCoordinates(),
    coordinates.SphericalCoordinates(),
    coordinates.CylindricalCoordinates(),
    coordinates.BipolarCoordinates(),
    coordinates.BipolarCoordinates(3),
    coordinates.BisphericalCoordinates(),
    coordinates.BisphericalCoordinates(3),
]


@pytest.mark.parametrize("c", COORDINATES)
def test_basic_coordinates(c, rng):
    """Test basic coordinate properties."""
    assert len(c.coordinate_limits) == c.dim
    assert len(c.axes) == c.dim
    x = rng.uniform(size=c.dim)
    p = c.pos_from_cart(x)
    np.testing.assert_allclose(c.pos_to_cart(p), x)

    assert pickle.loads(pickle.dumps(c)) == c


@pytest.mark.parametrize("c", COORDINATES)
def test_basic_coordinate_arrays(c, rng):
    """Test conversion of coordinates given in arrays."""
    x = rng.uniform(size=(7, c.dim))
    p = c.pos_from_cart(x)
    assert p.shape == (7, c.dim)
    np.testing.assert_allclose(c.pos_to_cart(p), x)

    xT = x.T
    assert xT.shape == (c.dim, 7)
    pT = c.pos_from_cart(xT, axis=0)
    np.testing.assert_allclose(pT, p.T)
    np.testing.assert_allclose(c.pos_to_cart(pT, axis=0), xT)


@pytest.mark.parametrize("c", COORDINATES)
def test_coordinate_volume_factors(c, rng):
    """Test basic coordinate properties."""
    p1 = c.pos_from_cart(rng.uniform(-1, 1, size=c.dim))
    p2 = c.pos_from_cart(rng.uniform(-1, 1, size=c.dim))
    p_l = np.minimum(p1, p2)
    p_h = np.maximum(p1, p2)
    vol1 = c.cell_volume(p_l, p_h)
    vol2 = coordinates.CoordinatesBase._cell_volume(c, p_l, p_h)
    assert vol2 == pytest.approx(vol1)


@pytest.mark.parametrize("c", COORDINATES)
def test_coordinate_metric(c, rng):
    x = rng.uniform(size=c.dim)
    p = c.pos_from_cart(x)

    # test mapping Jacobian
    J1 = coordinates.CoordinatesBase._mapping_jacobian(c, p)
    J2 = c.mapping_jacobian(p)
    np.testing.assert_almost_equal(J1, J2)

    # test volume element
    v1 = coordinates.CoordinatesBase._volume_factor(c, p)
    v2 = c.volume_factor(p)
    assert v1 == pytest.approx(v2)
    if c.right_handed:
        assert v2 == pytest.approx(np.linalg.det(J2))
    else:
        assert v2 == pytest.approx(-np.linalg.det(J2))

    g = c.metric(p)
    det_g = np.linalg.det(g)
    det_J = np.linalg.det(J2)
    assert det_g == pytest.approx(det_J**2)


@pytest.mark.parametrize("c", COORDINATES)
def test_coordinate_vector_fields(c, rng):
    """Test basic coordinate properties."""
    # anchor point
    x1 = rng.uniform(-1, 1, size=c.dim)
    p = c.pos_from_cart(x1)

    # rotation must be orthogonal matrices
    rot = c.basis_rotation(p)
    if c.right_handed:
        assert np.linalg.det(rot) == pytest.approx(1)
    else:
        assert np.linalg.det(rot) == pytest.approx(-1)
    np.testing.assert_allclose(rot @ rot.T, np.eye(c.dim), atol=1e-16)

    # vector components
    for i in range(c.dim):
        v = np.eye(c.dim)[i]

        eps = 1e-8
        x2 = c.pos_to_cart(p + eps * v)  # slightly moved point
        dx = (x2 - x1) / eps
        dx /= np.linalg.norm(dx)
        np.testing.assert_allclose(dx, c.vec_to_cart(p, v), atol=1e-6)


def test_invalid_coordinates():
    """Test some invalid initializations."""
    with pytest.raises(ValueError):
        coordinates.CartesianCoordinates(0)
    with pytest.raises(ValueError):
        coordinates.CartesianCoordinates(-1)
    with pytest.raises(ValueError):
        coordinates.BipolarCoordinates(0)
    with pytest.raises(ValueError):
        coordinates.BipolarCoordinates(-1)
    with pytest.raises(ValueError):
        coordinates.BisphericalCoordinates(0)
    with pytest.raises(ValueError):
        coordinates.BisphericalCoordinates(-1)
