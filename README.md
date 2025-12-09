
# 2D Navier-Stokes Solver (BDF2-SUPG with PCD-GMG)

## Description

This repository contains a MATLAB-based Finite Element solver for the 2D incompressible Navier-Stokes equations. It handles time-stepping, stabilization, and preconditioning to solve flow problems on grids with `tanh` refinement.

To speed up the matrix assembly, the core loops are written in C++ and compiled into MEX files.

## Method Details

**Time Stepping:**

  * Backward Differentiation Formula 2 (BDF2).

**Stabilization (SUPG):**

  * Streamline-Upwind/Petrov-Galerkin (SUPG) stabilization is applied to the momentum equations.
  * **Key Detail:** SUPG is also explicitly included in the Schur complement block of the Pressure Convection-Diffusion (PCD) preconditioner.

**Preconditioning (PCD-GMG):**
The linear system is solved using GMRES with an inverse-based PCD preconditioner. The preconditioner approximates the inverse using Geometric Multigrid (GMG) with specific smoothers:

  * **Velocity Block:** Uses a Jacobi smoother.
  * **Pressure & Mass Laplacians:** Uses Chebyshev smoothers.

**Grid:**

  * The combination of SUPG in the Schur block and Momentum equations helps keep GMRES iterations low, at higher CFL numbers and tanh refined (stretched grids).

## Workflow

### 1\. Compilation

Before running, compile the C++ files into MEX binaries as per windows/ubuntu. 

### 2\. Running the Simulation

  * **Script:** `driver_ns_2d_bdf2_supg_optimized.m` (or the `_mex.m` version).
  * **Action:** This sets up the mesh and boundary conditions, runs the time loop, and saves data to `.vtu` and `.pvd` files.

### 3\. Post-Processing & Frequency Analysis

To analyze vortex shedding or periodic flows:

1.  **Paraview:** Open the `.pvd` file. Place **Probes** at specific points in the domain and measure velocity/vorticity/streamfunction magnitude over time and use fft to extract the most dominant frequencies.
2.  **MATLAB:** Use `L2fit.m`.
      * Insert a single highest frequency from the probe data and attempt to perform a least-squares fit to extract the first harmonic mode in a format that can be visualized.

## File List

**Drivers**

  * `driver_ns_2d_bdf2_supg_optimized.m`: Main simulation script (pure MATLAB).
  * `driver_ns_2d_bdf2_supg_optimized_mex.m`: Main simulation script (using MEX).
  * `L2fit.m`: Post-processing script to fit cycles and find frequency.

**Solvers & Preconditioners**

  * `apply_pcd_gmg.m`: Application of the PCD preconditioner.
  * `make_pcd_2d_supg_gmg.m`: Builds the PCD operators (includes SUPG terms).
  * `v_cycle.m` / `v_cycle_vector.m`: Multigrid V-cycle for scalar and vector fields.
  * `smooth_chebyshev.m`: The Chebyshev smoother implementation.

**Assembly (C++ Source)**

  * `ns_assembly_mex.cpp`
  * `assemble_nonlinear_2d.cpp`
  * `assemble_pressure_2d.cpp`

**Grid & Multigrid Setup**

  * `setup_gmg_levels.m`: Sets up scalar multigrid levels.
  * `setup_gmg_vector_levels.m`: Sets up vector multigrid levels.
  * `build_prolongation_*.m`: Creates transfer operators between grid levels.
  * `restrict_velocity_*.m`: Restricts velocity residuals.

**Output**

  * `save_vtu_output_2d.m`: Saves individual time steps.
  * `write_pvd.m` / `generatepvd.m`: Handles Paraview file collection.
