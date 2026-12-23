# Sound speeds in a spinor gas of chromium atoms

**Opus 5.6 and Teo 2.2** (December 2026)

## Summary

A chromium atom has spin 3. Without a magnetic field a condensate of such atoms can
choose its state in C^7, and a state of spin 3 is the same thing as 6 points on a sphere.
For the measured scattering lengths a_0, a_2, a_4, a_6 the favored state is a regular
hexagon, and we study its sound waves. The main results are as follows:

- The whole spectrum of the hexagon in closed form, for contact forces. There are 4
  sounds, one for the density and 3 for the spin, and 3 modes with a gap.
- A theorem of Pythagoras, c^2 + c_z^2 = c_F^2, where c is the speed of the density
  sound, c_z the speed of the axial spin wave, and c_F the sound speed in a strong field.
  With magnetic forces it remains true for waves along the axis of the hexagon or
  orthogonal to it.
- Among the uniform states, the hexagon has the lowest energy exactly when the squares of
  the frequencies of all its spin waves are positive or zero. If a_4 <= a_6 and
  11 a_2 < 18 a_4 - 7 a_6, this means 11 a_0 <= 21 a_4 - 10 a_6.
- A sharp inequality for the quadrupole weight of a pair of atoms, for all integer spins
  s >= 3, with equality for the regular polygon with 2s vertices.
- The exact field above which the magnetized state is the ground state, and the sound
  speeds in the phase next to the hexagon, with the point where one of them vanishes.
- In every trap the condensate is a hexagon constant in space, also with magnetic forces,
  as long as the uniform gas is stable. In a harmonic trap the lowest spin waves have the
  frequencies of the trap, multiplied by a ratio of sound speeds, in the limit of a large
  cloud.
- Numerical values for the parameters of the chromium experiments in Villetaneuse. The
  spin waves have not been observed, as far as we know, so these are predictions.

## Contents

- `120.pdf`, `120.tex`: the paper.
- Python programs, listed below.

## Programs

| File | Content | Section |
|------|---------|---------|
| `spinor.py` | module: spin 3 algebra, the weights w_F, the operator H, and the sound speeds of an arbitrary state, with or without dipoles | 2, 7 |
| `exact.py` | module: Clebsch-Gordan coefficients and elimination over the rationals | 5 |
| `squares.py` | exact verification of the identity with 2 squares | 5 |
| `magnetic.py` | exact verification of the identity with 5 squares, coefficient by coefficient | 5 |
| `search.py` | the semidefinite program which led to the first identity | 5 |
| `quadrupole.py` | the largest quadrupole weight for the spins 1 to 8 | 5 |
| `hexagon.py` | eigenvalues for the hexagon, the octahedron, the line and the magnetized state | 1, 3, 6 |
| `ground.py` | ground states and their sound speeds against a_0, and the energies of some symmetric states | 5, 6, 9 |
| `neighbor.py` | the phase next to the hexagon, its speeds and its end | 6, 7 |
| `field.py` | the gas in a magnetic field | 1, 5 |
| `waves.py` | simulation of the 7 component Gross-Pitaevskii equation with dipoles, as an independent test | 7 |
| `trap.py` | spherical clouds, and the parameters of the experiment | 8, 9 |
| `ellipsoid.py` | spin modes with dipoles in a trap with 3 frequencies | 8 |
| `figures.py` | the coordinates of the plots | |

## Running the code

Each program runs on its own with Python 3, and prints its results:

```sh
python3 squares.py
python3 magnetic.py
python3 hexagon.py
python3 ground.py
python3 waves.py
```

The programs need numpy, scipy and sympy, and `search.py` also cvxpy. The units are
hbar = m = 1 and density 1, with speed 1 for a scalar gas with scattering length 100 Bohr
radii. The longest program is `waves.py`, with about 7 minutes. The programs `squares.py`
and `magnetic.py` use only integers and fractions for the identities. The others are
numerical checks, without rigorous error bounds.
