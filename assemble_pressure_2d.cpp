#include "mex.h"
#include <omp.h>
#include <cmath>
#include <vector>

// 2D Gauss Quadrature (3x3 ensures accuracy for the Q2 velocity coefficient)
const double GP[] = {-0.774596669241483, 0.0, 0.774596669241483};
const double GW[] = {0.555555555555556, 0.888888888888889, 0.555555555555556};

// Q1 Basis (Pressure) - 4 Nodes
void eval_Q1(double xi, double eta, double* psi, double* dpsi_xi, double* dpsi_eta) {
    psi[0] = 0.25*(1-xi)*(1-eta);
    psi[1] = 0.25*(1+xi)*(1-eta);
    psi[2] = 0.25*(1+xi)*(1+eta);
    psi[3] = 0.25*(1-xi)*(1+eta);

    dpsi_xi[0] = -0.25*(1-eta); dpsi_eta[0] = -0.25*(1-xi);
    dpsi_xi[1] =  0.25*(1-eta); dpsi_eta[1] = -0.25*(1+xi);
    dpsi_xi[2] =  0.25*(1+eta); dpsi_eta[2] =  0.25*(1+xi);
    dpsi_xi[3] = -0.25*(1+eta); dpsi_eta[3] =  0.25*(1-xi);
}

// Q2 Basis (Velocity) - Just needed for interpolating U at Gauss point
void eval_Q2_val(double xi, double eta, double* phi) {
    double L[3], M[3];
    L[0] = 0.5*xi*(xi-1); L[1] = 1-xi*xi; L[2] = 0.5*xi*(xi+1);
    M[0] = 0.5*eta*(eta-1); M[1] = 1-eta*eta; M[2] = 0.5*eta*(eta+1);
    
    // Order: (-1,-1), (1,-1), (1,1), (-1,1), (0,-1), (1,0), (0,1), (-1,0), (0,0)
    // Maps to: Corners (0,1,2,3), Midsides (4,5,6,7), Center (8)
    int idx_x[] = {0, 2, 2, 0, 1, 2, 1, 0, 1};
    int idx_y[] = {0, 0, 2, 2, 0, 1, 2, 1, 1};
    
    // Remap to standard Q2 order used in Part 1 (Corners, Mid, Center)
    int map[] = {0, 2, 8, 6, 1, 5, 7, 3, 4}; 

    for(int i=0; i<9; i++) {
        phi[i] = L[idx_x[map[i]]] * M[idx_y[map[i]]];
    }
}

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    // Inputs: Dims, Xc, Yc, Ux, Uy, Params
    double *dims = mxGetPr(prhs[0]);
    int Nx = (int)dims[0];
    int Ny = (int)dims[1];
    
    double *Xc = mxGetPr(prhs[1]);
    double *Yc = mxGetPr(prhs[2]);
    double *Ux = mxGetPr(prhs[3]); // Size N_nodes_velocity
    double *Uy = mxGetPr(prhs[4]);
    
    double *params = mxGetPr(prhs[5]);
    double rho = params[0];
    double mu  = params[1];
    double dt  = params[2];
    double CI  = params[3];

    int num_elem = Nx * Ny;
    
    // Output: Q1-Q1 Matrix Triplets (4x4 = 16 entries per element)
    size_t nz_max = num_elem * 16;
    plhs[0] = mxCreateDoubleMatrix(nz_max, 1, mxREAL);
    plhs[1] = mxCreateDoubleMatrix(nz_max, 1, mxREAL);
    plhs[2] = mxCreateDoubleMatrix(nz_max, 1, mxREAL);
    
    double *rows = mxGetPr(plhs[0]);
    double *cols = mxGetPr(plhs[1]);
    double *vals = mxGetPr(plhs[2]);

    int nx_u = 2*Nx + 1;
    int nx_p = Nx + 1;

    omp_set_num_threads(32);

    #pragma omp parallel for
    for (int e = 0; e < num_elem; e++) {
        int ex = e % Nx;
        int ey = e / Nx;
        double hx = Xc[ex+1] - Xc[ex];
        double hy = Yc[ey+1] - Yc[ey];
        
        // Q1 DOF Indices (Pressure)
        int nodes_p[4];
        nodes_p[0] = ex + ey*nx_p;         // Bottom-Left
        nodes_p[1] = (ex+1) + ey*nx_p;     // Bottom-Right
        nodes_p[2] = (ex+1) + (ey+1)*nx_p; // Top-Right
        nodes_p[3] = ex + (ey+1)*nx_p;     // Top-Left

        // Q2 DOF Indices (Velocity) - Needed to fetch advection field
        int nodes_u[9];
        int base_x = 2*ex; int base_y = 2*ey;
        int k=0;
        for(int j=0; j<=2; j++) {
            for(int i=0; i<=2; i++) {
                nodes_u[k++] = (base_x + i) + (base_y + j)*nx_u; 
            }
        }
        // Remap to Corners, Midsides, Center
        int map[] = {0, 2, 8, 6, 1, 5, 7, 3, 4};
        int dofs_u[9];
        for(int i=0; i<9; i++) dofs_u[i] = nodes_u[map[i]];

        // Fetch Velocity Element
        double u_el[9], v_el[9];
        for(int i=0; i<9; i++) {
            u_el[i] = Ux[dofs_u[i]];
            v_el[i] = Uy[dofs_u[i]];
        }

        double Ke[4][4] = {0};

        for (int i_gp = 0; i_gp < 3; i_gp++) {
            for (int j_gp = 0; j_gp < 3; j_gp++) {
                double xi = GP[i_gp];
                double eta = GP[j_gp];
                double wt = GW[i_gp] * GW[j_gp] * (hx*hy/4.0);

                // Eval Basis
                double psi[4], dpsi_xi[4], dpsi_eta[4], phi_u[9];
                eval_Q1(xi, eta, psi, dpsi_xi, dpsi_eta);
                eval_Q2_val(xi, eta, phi_u);
                
                // Map Gradients
                double dpsi_dx[4], dpsi_dy[4];
                for(int n=0; n<4; n++) {
                    dpsi_dx[n] = dpsi_xi[n] * (2.0/hx);
                    dpsi_dy[n] = dpsi_eta[n] * (2.0/hy);
                }

                // Interpolate Velocity
                double u_g = 0, v_g = 0;
                for(int n=0; n<9; n++) {
                    u_g += phi_u[n] * u_el[n];
                    v_g += phi_u[n] * v_el[n];
                }

                // SUPG Tau (Scalar)
                double vel_mag = sqrt(u_g*u_g + v_g*v_g) + 1e-12;
                double h_k = pow(pow(2.0*vel_mag/hx, 2) + pow(2.0*vel_mag/hy, 2), -0.5);
                double term1 = 4.0 / (dt * dt); // Reaction scale
                double term2 = (2.0 * vel_mag / h_k) * (2.0 * vel_mag / h_k); 
                double term3 = 9.0 * pow(4.0 * mu / (rho * h_k * h_k), 2); 
                double tau = pow(term1 + term2 + term3, -0.5);

                for (int i=0; i<4; i++) {
                    // Test Function: w = psi_i + tau * (u.grad(psi_i))
                    double supg_test = tau * (u_g * dpsi_dx[i] + v_g * dpsi_dy[i]);
                    
                    for (int j=0; j<4; j++) {
                        // Matrix: Advection Operator (u.grad(psi_j))
                        double adv_j = u_g * dpsi_dx[j] + v_g * dpsi_dy[j];
                        
                        // Galerkin: psi_i * adv_j
                        Ke[i][j] += wt * psi[i] * adv_j;
                        
                        // SUPG: supg_test * adv_j
                        Ke[i][j] += wt * supg_test * adv_j;
                    }
                }
            }
        }

        // Fill Global
        long long offset = (long long)e * 16;
        int count = 0;
        for (int row=0; row<4; row++) {
            for (int col=0; col<4; col++) {
                rows[offset + count] = (double)(nodes_p[row] + 1);
                cols[offset + count] = (double)(nodes_p[col] + 1);
                vals[offset + count] = Ke[row][col];
                count++;
            }
        }
    }
}