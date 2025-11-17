# Two-Body Problem Simulation: Earth-Moon System

This project simulates the true two-body problem, modeling Earth and Moon orbiting their common barycenter. The simulation uses **adaptive Dormand-Prince RK45 integration** to achieve high-accuracy results.

## Features

- Simulates both Earth and Moon as moving bodies.
- Tracks positions, velocities, and center of mass.
- Computes and monitors **conservation laws**: total energy, angular momentum, and linear momentum.
- Calculates **Keplerian elements** (semi-major axis, eccentricity, true anomaly) for relative motion.
- Adaptive time-stepping ensures numerical accuracy.
- Visualizes:
  - Orbital trajectories
  - Conservation errors over time
  - Orbital separation
  - Step size evolution and integration performance

## Installation

1. Clone the repository:
   ```bash
   git clone <https://github.com/mansurby/Earth-Moon-Two-Body-Problem>
2. Install dependencies:
pip install numpy matplotlib

## Usage
Run simulation with:
Python P2C_Earth_Moon_RK45_CORRECTED.py

The simulation prints initial parameters and conservation analysis.
Plots are generated for orbital trajectories, conservation errors, Keplerian elements, and integration performance.
1. Physical Constants
2. Gravitational constant (G)
3. Earth and Moon masses
4. Earth-Moon separation

# Customization
Adjust the number of orbits to simulate by modifying ORBITS.
Change error tolerance or adaptive step parameters (TOL, MIN_DT, MAX_DT) to explore accuracy vs. performance.

# References
Dormand, J. R., & Prince, P. J. (1980). A family of embedded Runge-Kutta formulae.
Classical two-body problem in celestial mechanics.
