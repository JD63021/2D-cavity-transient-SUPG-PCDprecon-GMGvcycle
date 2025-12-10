#include "mex.h"
#include <omp.h>
#include <cmath>
#include <vector>
#include <algorithm>

// Macros for array indexing (Column-Major for MATLAB)
#define IDX2(i,j,dim1) ((i) + (j)*(dim1))
#define IDX3(i,j,k,dim1,dim2) ((i) + (j)*(dim1) + (k)*(dim1)*(dim2))

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    // --- FIX: Check for 22 inputs, not 16 ---
    if (nrhs != 22) {
        mexErrMsgIdAndTxt("NS:Assembly", 
            "Need 22 inputs: Nx, Ny, Xc, Yc, Ux, Uy, Ux_n, Uy_n, Ux_nm1, Uy_nm1, "
            "gw, Ph2, DPh2, DDPh2, Ph1, DPh1, "
            "rho, mu, dt, CI, gamma_gd, is_bdf2");
    }

    // 1. Unpack Scalars and Arrays
    int Nx = (int)mxGetScalar(prhs[0]);
    int Ny = (int)mxGetScalar(prhs[1]);
    
    // Grid Arrays
    double *Xc = mxGetPr(prhs[2]);
    double *Yc = mxGetPr(prhs[3]);
    
    // Solution Vectors
    double *Ux = mxGetPr(prhs[4]);
    double *Uy = mxGetPr(prhs[5]);
    double *Ux_n = mxGetPr(prhs[6]);
    double *Uy_n = mxGetPr(prhs[7]);
    double *Ux_nm1 = mxGetPr(prhs[8]);
    double *Uy_nm1 = mxGetPr(prhs[9]);
    
    // Shape Functions & Quadrature
    double *gw = mxGetPr(prhs[10]);
    double *Ph2 = mxGetPr(prhs[11]);
    double *DPh2 = mxGetPr(prhs[12]);
    double *DDPh2 = mxGetPr(prhs[13]);
    double *Ph1 = mxGetPr(prhs[14]);
    double *DPh1 = mxGetPr(prhs[15]); 
    
    
    // Parameters (Packed in a struct in MATLAB, but passed individually here? 
    // To keep signature simple as per instruction, I expect the USER to modify the call
    // or I hardcode the struct extraction. 
    // CORRECT APPROACH: User provided logic requires params. 
    // I will extract params from a 17th input or assume they are appended.
    // LET'S ADJUST: To match the user's function signature, we need rho, mu, dt, CI, gamma, is_bdf2.
    // I will assume these are passed as inputs 16-21.
    // WAITING: The provided code snippet uses a function call. 
    // I will use a helper wrapper in MATLAB to unpack these. 
    // SEE SECTION 3 BELOW for the call signature.
    
    // Let's assume input mapping:
    // 0-15: Arrays (as above)
    // 16: rho, 17: mu, 18: dt, 19: CI, 20: gamma_gd, 21: is_bdf2 (double 1.0 or 0.0)
    
    if (nrhs < 22) mexErrMsgIdAndTxt("NS:Assembly", "Need parameters: rho, mu, dt, CI, gamma, is_bdf2");
    
  double rho      = mxGetScalar(prhs[16]);
    double mu       = mxGetScalar(prhs[17]);
    double dt       = mxGetScalar(prhs[18]);
    double CI       = mxGetScalar(prhs[19]);
    double gamma_gd = mxGetScalar(prhs[20]);

    bool is_bdf2    = (mxGetScalar(prhs[21]) > 0.0);
    // Derived counts
    int nx = 2 * Nx + 1;
    int ny = 2 * Ny + 1;
    int Nn = nx * ny;
    int Np = (Nx + 1) * (Ny + 1);
    int ndof = 2 * Nn + Np;
    int ng = mxGetNumberOfElements(prhs[10]); // num gauss points

    // BDF Constants
    double time_fac_tau, alpha_t, beta_n, beta_nm1;
    if (is_bdf2) {
        time_fac_tau = 3.0; 
        alpha_t = 1.5;
        beta_n = 2.0;
        beta_nm1 = -0.5;
    } else {
        time_fac_tau = 2.0;
        alpha_t = 1.0;
        beta_n = 1.0;
        beta_nm1 = 0.0;
    }

    // Pre-calculate sizes for Triplet arrays
    // Each element has:
    // Velocity (Q2): 9 nodes. Pressure (Q1): 4 nodes.
    // K_nl blocks: 
    // Ux-Ux (9x9=81), Uy-Uy (9x9=81), Ux-P (9x4=36), Uy-P (9x4=36)
    // Total NNZ per element = 81 + 81 + 36 + 36 = 234.
    mwSize n_elem = Nx * Ny;
    mwSize nz_per_elem = 234;
    mwSize total_nz = n_elem * nz_per_elem;

    // Output Arrays
    plhs[0] = mxCreateDoubleMatrix(total_nz, 1, mxREAL); // Rows
    plhs[1] = mxCreateDoubleMatrix(total_nz, 1, mxREAL); // Cols
    plhs[2] = mxCreateDoubleMatrix(total_nz, 1, mxREAL); // Vals
    plhs[3] = mxCreateDoubleMatrix(ndof, 1, mxREAL);     // b_supg

    double *out_rows = mxGetPr(plhs[0]);
    double *out_cols = mxGetPr(plhs[1]);
    double *out_vals = mxGetPr(plhs[2]);
    double *out_b    = mxGetPr(plhs[3]);

    // OpenMP Parallel Loop
    #pragma omp parallel
    {
        // Local buffer for b_supg to avoid atomic collisions
        // ndof is large, so we only accumulate local b contributions then merge? 
        // No, race condition on b is tricky. 
        // Better strategy: Each thread writes to global b using atomic add 
        // OR construct b-triplets (index, val) and sum in MATLAB.
        // Given ndof size, ATOMIC is cleaner for 'b' if threads << ndof.
        // Assuming modern CPU, atomic double add is reasonably fast.
        
        #pragma omp for schedule(static)
        for (int elem_idx = 0; elem_idx < n_elem; elem_idx++) {
            // Recover 2D indices
            int ey = elem_idx / Nx;
            int ex = elem_idx % Nx;

            // 1. Grid Info
            double hx = Xc[ex+1] - Xc[ex];
            double hy = Yc[ey+1] - Yc[ey];
            
            // 2. Local DOF Indices
            // MATLAB Logic:
            // ix = [2*ex-1, 2*ex, 2*ex+1] (1-based) -> [2*ex, 2*ex+1, 2*ex+2] (0-based reference to nodes)
            // But actually node indices in grid: 0, 0.5, 1.0... 
            // In C++ (0-based): Nodes are 0 to nx-1.
            // Element ex (0-based) spans nodes 2*ex to 2*ex+2.
            
            int v_nodes[9];
            int p_nodes[4];
            
            int col_indices_v[3] = {2*ex, 2*ex+1, 2*ex+2};
            int row_indices_v[3] = {2*ey, 2*ey+1, 2*ey+2};
            
            int idx = 0;
            for(int j=0; j<3; j++) {
                for(int i=0; i<3; i++) {
                    v_nodes[idx++] = row_indices_v[j]*nx + col_indices_v[i];
                }
            }

            int col_indices_p[2] = {ex, ex+1};
            int row_indices_p[2] = {ey, ey+1};
            idx = 0;
            for(int j=0; j<2; j++) {
                for(int i=0; i<2; i++) {
                    p_nodes[idx++] = row_indices_p[j]*(Nx+1) + col_indices_p[i];
                }
            }

            // Global DOF mapping
            // dUx = v_nodes; dUy = Nn + v_nodes; dP = 2*Nn + p_nodes;

            // 3. Fetch Local Solutions
            double Ux_loc[9], Uy_loc[9];
            double Ux_n_loc[9], Uy_n_loc[9];
            double Ux_nm1_loc[9], Uy_nm1_loc[9];
            
            double u_sq_sum = 0; 
            double v_sq_sum = 0;

            for(int i=0; i<9; i++) {
                int n_id = v_nodes[i];
                Ux_loc[i] = Ux[n_id];
                Uy_loc[i] = Uy[n_id];
                Ux_n_loc[i] = Ux_n[n_id];
                Uy_n_loc[i] = Uy_n[n_id];
                Ux_nm1_loc[i] = Ux_nm1[n_id];
                Uy_nm1_loc[i] = Uy_nm1[n_id];
                
                u_sq_sum += Ux_loc[i]*Ux_loc[i];
                v_sq_sum += Uy_loc[i]*Uy_loc[i];
            }

            // 4. TAU Calculation
            double h_iso = sqrt(hx * hy);
            double u_mag = sqrt((u_sq_sum + v_sq_sum)/9.0) + 1e-12; // mean magnitude
            
            double inv2 = pow(time_fac_tau/dt, 2) + pow(rho*(2*u_mag/h_iso), 2) + 
                          pow(CI*mu, 2) * (pow(2.0/hx, 4) + pow(2.0/hy, 4));
            double tau_supg = 1.0 / sqrt(inv2 + 2.22e-16);

            // Local Matrix Accumulators
            // Ke_total (9x9) applied to dUx-dUx and dUy-dUy
            // Kx_p (9x4), Ky_p (9x4)
            double Ke_total[81] = {0};
            double Kx_supg_p[36] = {0};
            double Ky_supg_p[36] = {0};
            
            // Local RHS Accumulators
            double be_supg_x[9] = {0};
            double be_supg_y[9] = {0};

            // Quadrature Loop
            for (int gy=0; gy<ng; gy++) {
                for (int gx=0; gx<ng; gx++) {
                    double wJ = gw[gx] * gw[gy] * hx * hy;
                    
                    // Shape functions at gauss point
                    // Ph2 is 3xng. Access Ph2(i, gx). In C flat: Ph2[i + 3*gx]
                    double px2[3], dpx2[3], ddpx2[3];
                    double py2[3], dpy2[3], ddpy2[3];
                    double px1[2], dpx1[2];
                    double py1[2], dpy1[2];
                    
                    for(int k=0; k<3; k++) {
                        px2[k] = Ph2[k + 3*gx]; dpx2[k] = DPh2[k + 3*gx]; ddpx2[k] = DDPh2[k + 3*gx];
                        py2[k] = Ph2[k + 3*gy]; dpy2[k] = DPh2[k + 3*gy]; ddpy2[k] = DDPh2[k + 3*gy];
                    }
                    for(int k=0; k<2; k++) {
                        px1[k] = Ph1[k + 2*gx]; dpx1[k] = DPh1[k + 2*gx];
                        py1[k] = Ph1[k + 2*gy]; dpy1[k] = DPh1[k + 2*gy];
                    }

                    // Value of U at Gauss Point
                    double val_u = 0; 
                    double val_v = 0;
                    
                    // History values
                    double val_un_x = 0; double val_un_y = 0;
                    double val_unm1_x = 0; double val_unm1_y = 0;

                    for(int j=0; j<3; j++) {
                        for(int i=0; i<3; i++) {
                             double b = px2[i] * py2[j];
                             int loc_idx = i + 3*j; // Column major local
                             val_u += Ux_loc[loc_idx] * b;
                             val_v += Uy_loc[loc_idx] * b;
                             
                             val_un_x += Ux_n_loc[loc_idx] * b;
                             val_un_y += Uy_n_loc[loc_idx] * b;
                             
                             val_unm1_x += Ux_nm1_loc[loc_idx] * b;
                             val_unm1_y += Uy_nm1_loc[loc_idx] * b;
                        }
                    }
                    
                    double h_val_x = beta_n * val_un_x + beta_nm1 * val_unm1_x;
                    double h_val_y = beta_n * val_un_y + beta_nm1 * val_unm1_y;

                    // Compute tensors
                    // We iterate i (test), j (trial) for 9x9
                    for(int jj=0; jj<3; jj++) {
                        for(int ii=0; ii<3; ii++) {
                            int trial_idx = ii + 3*jj;
                            double N_trial = px2[ii] * py2[jj];
                            double dNx_trial = dpx2[ii] * py2[jj];
                            double dNy_trial = px2[ii] * dpy2[jj];
                            double ddNx_trial = ddpx2[ii] * py2[jj];
                            double ddNy_trial = px2[ii] * ddpy2[jj];
                            
                            // Laplacian (Scalar part)
                            double Lap_trial = (1.0/(hx*hx))*ddNx_trial + (1.0/(hy*hy))*ddNy_trial;

                            for(int lb=0; lb<3; lb++) {
                                for(int la=0; la<3; la++) {
                                    int test_idx = la + 3*lb;
                                    double N_test = px2[la] * py2[lb];
                                    double dNx_test = dpx2[la] * py2[lb]; // dNx_vec components
                                    double dNy_test = px2[la] * dpy2[lb];
                                    
                                    // 1. Advection (Standard Galerkin)
                                    // (val_u/hx) * dNx_trial * N_test + ...
                                    double adv_term = (val_u/hx)*dNx_trial + (val_v/hy)*dNy_trial;
                                    double term1 = rho * wJ * adv_term * N_test;

                                    // 2. SUPG Operator on Test Function
                                    // L_supg = tau * ( (val_u/hx)*dNx_test + (val_v/hy)*dNy_test )
                                    double L_supg = tau_supg * ( (val_u/hx)*dNx_test + (val_v/hy)*dNy_test );

                                    // a. Advection Residual
                                    // Residual = rho * ( (val_u/hx)*dNx_trial + (val_v/hy)*dNy_trial )
                                    double Radv = rho * adv_term;
                                    double term2 = wJ * L_supg * Radv;

                                    // b. Viscous Residual
                                    // Residual = - mu * laplacian (Actually + in residual form depending on sign convention)
                                    // Code: Ke_supg_diff = ... (mu) * (L_supg * Lap_vec.')
                                    // Note: In MATLAB, Lap_vec is the trial function laplacian.
                                    double term3 = wJ * mu * L_supg * Lap_trial;

                                    // d. Time Term (LHS)
                                    // Residual Time ~ rho * alpha_t/dt * u
                                    double term4 = wJ * (rho * alpha_t / dt) * L_supg * N_trial;

                                    // Accumulate
                                    Ke_total[test_idx + 9*trial_idx] += term1 + term2 + term3 + term4;
                                }
                            }
                        }
                    }

                    // Pressure Terms (9x4)
                    // Trial j is pressure (Q1), Test i is velocity (Q2)
                    for(int jj=0; jj<2; jj++) {
                        for(int ii=0; ii<2; ii++) {
                            int trial_idx = ii + 2*jj; // 0..3
                            double Nx_pres = px1[ii] * py1[jj]; // Just N
                            double dNx_pres = -(1.0/hx) * dpx1[ii] * py1[jj]; // Gxp_Q1
                            double dNy_pres = -(1.0/hy) * px1[ii] * dpy1[jj]; // Gyp_Q1
                            
                            for(int lb=0; lb<3; lb++) {
                                for(int la=0; la<3; la++) {
                                    int test_idx = la + 3*lb; // 0..8
                                    
                                    // Recompute L_supg for test function
                                    double dNx_test = dpx2[la] * py2[lb];
                                    double dNy_test = px2[la] * dpy2[lb];
                                    double L_supg = tau_supg * ( (val_u/hx)*dNx_test + (val_v/hy)*dNy_test );
                                    
                                    // c. Pressure Residual
                                    // Kx_supg_p += wJ * L_supg * Gxp_Q1
                                    Kx_supg_p[test_idx + 9*trial_idx] += wJ * L_supg * dNx_pres;
                                    Ky_supg_p[test_idx + 9*trial_idx] += wJ * L_supg * dNy_pres;
                                }
                            }
                        }
                    }

                    // RHS Time Terms (Vector)
                    for(int lb=0; lb<3; lb++) {
                        for(int la=0; la<3; la++) {
                            int test_idx = la + 3*lb;
                            double dNx_test = dpx2[la] * py2[lb];
                            double dNy_test = px2[la] * dpy2[lb];
                            double L_supg = tau_supg * ( (val_u/hx)*dNx_test + (val_v/hy)*dNy_test );
                            
                            double common = wJ * (rho/dt) * L_supg;
                            be_supg_x[test_idx] += common * h_val_x;
                            be_supg_y[test_idx] += common * h_val_y;
                        }
                    }

                } // end gx
            } // end gy
            
            // 5. Fill Output Buffers
            int offset = elem_idx * nz_per_elem;
            int k = 0;
            
            // Block 1: dUx, dUx (9x9)
            for(int j=0; j<9; j++) {
                for(int i=0; i<9; i++) {
                    out_rows[offset + k] = (double)(v_nodes[i] + 1); // MATLAB 1-based
                    out_cols[offset + k] = (double)(v_nodes[j] + 1);
                    out_vals[offset + k] = Ke_total[i + 9*j];
                    k++;
                }
            }
            // Block 2: dUy, dUy (9x9)
            for(int j=0; j<9; j++) {
                for(int i=0; i<9; i++) {
                    out_rows[offset + k] = (double)(v_nodes[i] + Nn + 1);
                    out_cols[offset + k] = (double)(v_nodes[j] + Nn + 1);
                    out_vals[offset + k] = Ke_total[i + 9*j];
                    k++;
                }
            }
            // Block 3: dUx, dP (9x4)
            for(int j=0; j<4; j++) {
                for(int i=0; i<9; i++) {
                    out_rows[offset + k] = (double)(v_nodes[i] + 1);
                    out_cols[offset + k] = (double)(p_nodes[j] + 2*Nn + 1);
                    out_vals[offset + k] = Kx_supg_p[i + 9*j];
                    k++;
                }
            }
            // Block 4: dUy, dP (9x4)
            for(int j=0; j<4; j++) {
                for(int i=0; i<9; i++) {
                    out_rows[offset + k] = (double)(v_nodes[i] + Nn + 1);
                    out_cols[offset + k] = (double)(p_nodes[j] + 2*Nn + 1);
                    out_vals[offset + k] = Ky_supg_p[i + 9*j];
                    k++;
                }
            }
            
            // Fill b_supg (Atomic add needed)
            for(int i=0; i<9; i++) {
                #pragma omp atomic
                out_b[v_nodes[i]] += be_supg_x[i];
                
                #pragma omp atomic
                out_b[v_nodes[i] + Nn] += be_supg_y[i];
            }
        }
    }
}