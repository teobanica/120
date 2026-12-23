# Sound speeds in a spinor gas of chromium atoms

Python 3 with NumPy, SciPy and SymPy. The program search.py also needs cvxpy. Run the programs from this folder.

Exact proofs, with integers and fractions only:

* `exact.py`: Clebsch-Gordan coefficients and elimination over the rationals.
* `squares.py`: the identity with 2 squares, and the weights of the regular polygons (Section 5).
* `magnetic.py`: the identity with 5 squares, compared coefficient by coefficient (Section 5).

Numerical programs:

* `spinor.py`: spin 3 algebra. The weights w_F, the operator H, the sound speeds of an arbitrary state, with or without dipoles.
* `hexagon.py`: eigenvalues for the hexagon, the octahedron, the line and the magnetized state (Sections 1, 3, 6).
* `search.py`: the semidefinite program which led to the first identity.
* `quadrupole.py`: the largest quadrupole weight for the spins 1 to 8 (Section 5).
* `ground.py`: ground states and their sound speeds against the scattering length a_0 (Sections 5, 6, 9).
* `neighbor.py`: the phase next to the hexagon, its speeds and its end (Sections 6, 7).
* `field.py`: the gas in a magnetic field (Sections 1, 5). The magnetization curve is printed by figures.py.
* `waves.py`: simulation of the 7 component Gross-Pitaevskii equation with dipoles, as an independent test (Section 7).
* `trap.py`: spherical clouds, and the parameters of the experiment (Sections 8, 9).
* `ellipsoid.py`: spin modes with dipoles in a trap with 3 frequencies (Section 8).
* `figures.py`: coordinates of the plots.

Units: hbar = m = 1, density 1, and speed 1 for a scalar gas with scattering length 100 Bohr radii. No data files
are needed. The numerical programs give no rigorous error bounds. The longest one is waves.py, with about 7 minutes.
