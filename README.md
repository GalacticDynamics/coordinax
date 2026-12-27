<h1 align='center'> coordinax </h1>
<h3 align="center">Coordinates in JAX</h3>

<p align="center">
    <a href="https://pypi.org/project/coordinax/"> <img alt="PyPI: coordinax" src="https://img.shields.io/pypi/v/coordinax?style=flat" /> </a>
    <a href="https://pypi.org/project/coordinax/"> <img alt="PyPI versions: coordinax" src="https://img.shields.io/pypi/pyversions/coordinax" /> </a>
    <a href="https://coordinax.readthedocs.io/en/"> <img alt="ReadTheDocs" src="https://img.shields.io/badge/read_docs-here-orange" /> </a>
    <a href="https://pypi.org/project/coordinax/"> <img alt="coordinax license" src="https://img.shields.io/github/license/GalacticDynamics/coordinax" /> </a>
</p>
<p align="center">
    <a href="https://github.com/GalacticDynamics/coordinax/actions"> <img alt="CI status" src="https://github.com/GalacticDynamics/coordinax/workflows/CI/badge.svg" /> </a>
    <a href="https://coordinax.readthedocs.io/en/"> <img alt="ReadTheDocs" src="https://readthedocs.org/projects/coordinax/badge/?version=latest" /> </a>
    <a href="https://codecov.io/gh/GalacticDynamics/coordinax"> <img alt="codecov" src="https://codecov.io/gh/GalacticDynamics/coordinax/graph/badge.svg" /> </a>
    <a href="https://app.codspeed.io/GalacticDynamics/coordinax?utm_source=badge"><img alt="CodSpeed" src="https://img.shields.io/endpoint?url=https://codspeed.io/badge.json" /> </a>
    <a href="https://scientific-python.org/specs/spec-0000/"> <img alt="ruff" src="https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038" /> </a>
    <a href="https://docs.astral.sh/ruff/"> <img alt="ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json" /> </a>
    <a href="https://github.com/j178/prek"> <img alt="prek" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json" /> </a>
</p>

---

Coordinax enables calculations with coordinates in [`JAX`](https://jax.readthedocs.io/en/latest/). Built on [`equinox`](https://docs.kidger.site/equinox/) and [`quax`](https://github.com/patrick-kidger/quax), with unit-support using [`unxt`](https://github.com/GalacticDynamics/unxt)

## Installation &nbsp; [![PyPI platforms][pypi-platforms]][pypi-link] [![PyPI version][pypi-version]][pypi-link]

<!-- [![Conda-Forge][conda-badge]][conda-link] -->

```bash
pip install coordinax
```

## Quick Start &nbsp; [![Read The Docs](https://img.shields.io/badge/read_docs-here-orange)](https://coordinax.readthedocs.io/en/)

### Concepts

- Specialized quantities: scalar coordinate quantities with units, including `Angle` (directional values on $S^1$ with explicit wrapping) and `Distance` (length-valued quantity), plus astronomy-facing forms like `Parallax` and `DistanceModulus`.
- Charts: a coordinate chart / component schema (names + physical dimensions). A chart does not store numerical values.
- Representation: geometric meaning of components, encoded as (geometry, basis, semantics), e.g. `point`, `coord_vel`, `phys_acc`.
- Point: data + chart + representation, converted by chart transition maps. Its arithmetic is affine: `p - q` is a displacement and `p + d` is a point.

## Modules

The most common import is the high-level user API:

```python
import coordinax as cx
```

### Specialized Quantities

```pycon
>>> import coordinax as cx
>>> import unxt as u

>>> a = cx.Angle(30.0, "deg")
>>> d = cx.Distance(10.0, "kpc")
>>> u.uconvert("rad", a)
Angle(0.52359878, 'rad')
```

```pycon
>>> import unxt as u
>>> u.uconvert("rad", a)
Angle(0.52359878, 'rad')

```

### Charts and Point Maps

Transform point coordinates between charts with `pt_map`:

```pycon
>>> import coordinax as cx
>>> import unxt as u

>>> q = {"x": u.Q(1.0, "km"), "y": u.Q(2.0, "km"), "z": u.Q(3.0, "km")}
>>> q_sph = cx.pt_map(q, cx.cart3d, cx.sph3d)
>>> q_sph
{'r': Q(3.74165739, 'km'), 'theta': Angle(0.64052231, 'rad'), 'phi': Angle(1.10714872, 'rad')}
```

### Point Conversion

`Point` carries chart + representation metadata, so conversions preserve semantics:

```pycon
>>> import coordinax as cx

>>> vec = cx.Point.from_([1, 2, 3], "m")
>>> print(vec)
<Point: chart=Cart3D (x, y, z) [m]
    [1 2 3]>

>>> sph_vec = vec.cconvert(cx.sph3d)
>>> print(sph_vec)
<Point: chart=Spherical3D (r[m], theta[rad], phi[rad])
    [3.742 0.641 1.107]>
```

### Representations

Common representation constants are available from the high-level module:

```python
import coordinax as cx

cx.point  # point location data
cx.coord_vel  # coordinate-basis velocity components
cx.phys_vel  # physical-basis velocity components
```

### Manifolds

Use the built-in $S^2$ two-sphere and its round metric to measure angles between tangent vectors:

```pycon
>>> import jax.numpy as jnp
>>> import coordinax.charts as cxc
>>> import coordinax.manifolds as cxm
>>> import unxt as u

>>> # Unit two-sphere S^2 with its intrinsic round metric
>>> cxm.S2
HyperSphericalManifold(ndim=2)
>>> cxm.S2.metric
RoundMetric(ndim=2)

>>> # At the equator, measure the angle between northward and eastward tangents
>>> at = {"theta": u.Angle(jnp.pi / 2, "rad"), "phi": u.Angle(0.0, "rad")}
>>> u_north = {"theta": u.Angle(1.0, "rad"), "phi": u.Angle(0.0, "rad")}
>>> v_east = {"theta": u.Angle(0.0, "rad"), "phi": u.Angle(1.0, "rad")}
>>> cxm.S2.angle_between(cxc.sph2, u_north, v_east, at=at)
Angle(1.57079633, 'rad')
```

### Astronomy Frames

Astronomy frames require the `[astro]` extra (`pip install "coordinax[astro]"`) or to separately install the `coordinaxs.astro` package.

`to_frame` composes the full transformation chain automatically. The example below converts from ICRS to the Galactic bar frame, which co-rotates at pattern speed $\Omega_b$ relative to Galactocentric. A `TimeDep` operator captures the rotation; `TransformedReferenceFrame` wraps the base frame with it; `frame_transition` fuses the resulting ICRS -> GCF -> bar chain on-the-fly:

```pycon
>>> import jax.numpy as jnp
>>> import coordinax as cx
>>> import coordinaxs.astro as cxastro
>>> import coordinax.frames as cxf
>>> import coordinax.transforms as cxfm
>>> import unxt as u

>>> # ICRS -> Galactocentric (static: rotate, translate, rotate)
>>> sun = cx.Point.from_([0, 0, 0], "pc", cxastro.ICRS())
>>> print(sun.to_frame(cxastro.Galactocentric()))
<Point: chart=Cart3D (x, y, z) [pc]
    [-8121.973     0.       20.8  ]>

>>> # Bar frame co-rotating at Omega_b — TimeDep carries the t-dependence
>>> Omega_b = u.Q(0.0409, "rad/Myr")  # approx 40 km/s/kpc
>>> spin = cxfm.builders.RotationAboutAxis(-Omega_b, axis=jnp.array([0.0, 0.0, 1.0]))

>>> bar_frame = cxf.TransformedReferenceFrame(cxastro.Galactocentric(), cxfm.TimeDep(spin))

>>> # ICRS -> bar: frame_transition fuses all four operators
>>> cx.frame_transition(cxastro.ICRS(), bar_frame)
Composed((...))

>>> # Sun's ICRS-origin position expressed in the bar frame at t = 500 Myr
>>> print(sun.to_frame(bar_frame, t=u.Q(500.0, "Myr")))
<Point: chart=Cart3D (x, y, z) [pc]
    [ 240.763 8118.404   20.8  ]>
```

## Citation

[![DOI][zenodo-badge]][zenodo-link]

If you found this library to be useful in academic work, then please cite.

## Development

[![Actions Status][actions-badge]][actions-link] [![Documentation Status][rtd-badge]][rtd-link] [![codecov][codecov-badge]][codecov-link] [![SPEC 0 — Minimum Supported Dependencies][spec0-badge]][spec0-link] [![prek][prek-badge]][prek-link] [![ruff][ruff-badge]][ruff-link]

We welcome contributions!

For the local development workflow, see `docs/dev.md`. For pull request expectations, see `docs/contributing.md`.

Contributors and AI assistants: this repository ships a queryable code graph — see [CONTRIBUTING.md](.github/CONTRIBUTING.md#the-code-graph).

<!-- prettier-ignore-start -->
[actions-badge]:            https://github.com/GalacticDynamics/coordinax/workflows/CI/badge.svg
[actions-link]:             https://github.com/GalacticDynamics/coordinax/actions
[codecov-badge]:            https://codecov.io/gh/GalacticDynamics/unxt/graph/badge.svg
[codecov-link]:             https://codecov.io/gh/GalacticDynamics/unxt
[prek-badge]:               https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json
[prek-link]:                https://github.com/j178/prek
[pypi-link]:                https://pypi.org/project/coordinax/
[pypi-platforms]:           https://img.shields.io/pypi/pyversions/coordinax
[pypi-version]:             https://img.shields.io/pypi/v/coordinax
[rtd-badge]:                https://readthedocs.org/projects/coordinax/badge/?version=latest
[rtd-link]:                 https://coordinax.readthedocs.io/en/latest/?badge=latest
[ruff-badge]:               https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json
[ruff-link]:                https://docs.astral.sh/ruff/
[spec0-badge]:              https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038
[spec0-link]:               https://scientific-python.org/specs/spec-0000/
[zenodo-badge]:             https://zenodo.org/badge/DOI/10.5281/zenodo.15320465.svg
[zenodo-link]:              https://zenodo.org/doi/10.5281/zenodo.10850557

<!-- prettier-ignore-end -->
