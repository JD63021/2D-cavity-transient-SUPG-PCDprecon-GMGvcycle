#include "mex.h"
#include <omp.h>
#include <cmath>
#include <vector>
#include <algorithm>

// ------------------------------------------------------------------------
// Constants
// ------------------------------------------------------------------------
const double GP[] = {-0.774596669241483, 0.0, 0.774596669241483};
const double GW[] = {0.555555555555556, 0.888888888888889, 0.555555555555556};

// ------------------------------------------------------------------------
// Basis Evaluation
// ------------------------------------------------------------------------
void eval_basis_all(double xi, double eta, double inv_dx, double inv_dy,
                    double* phi, double* dphi_dx, double* dphi_dy, double* lap_phi,
                    double* psi, double* dpsi_dx, double* dpsi_dy) 
{
    // Q2 Basis (Velocity)
    double L[3], dL[3], ddL[3]; double M[3], dM[3], ddM[3];

    // Xi
    L[0] = 0.5*xi*(xi-1);   dL[0] = xi-0.5;      ddL[0] = 1.0;
    L[1] = 1-xi*xi;         dL[1] = -2*xi;       ddL[1] = -2.0;
    L[2] = 0.5*xi*(xi+1);   dL[2] = xi+0.5;      ddL[2] = 1.0;

    // Eta
    M[0] = 0.5*eta*(eta-1); dM[0] = eta-0.5;     ddM[0] = 1.0;
    M[1] = 1-eta*eta;       dM[1] = -2*eta;      ddM[1] = -2.0;
    M[2] = 0.5*eta*(eta+1); dM[2] = eta+0.5;     ddM[2] = 1.0;

    // Map Tensor(3x3) to Local(9)
    // 0:(-1,-1), 1:(1,-1), 2:(1,1), 3:(-1,1) (Corners)
    // 4:(0,-1), 5:(1,0), 6:(0,1), 7:(-1,0)   (Midsides)
    // 8:(0,0)                                (Center)
    int map[3][3] = {{0, 4, 1}, {7, 8, 5}, {3, 6, 2}};

    for(int j=0; j<3; j++) {     
        for(int i=0; i<3; i++) { 
            int k = map[j][i];
            phi[k]     = L[i] * M[j];
            dphi_dx[k] = dL[i] * M[j] * inv_dx; 
            dphi_dy[k] = L[i] * dM[j] * inv_dy;
            lap_phi[k] = (ddL[i]*M[j]*inv_dx*inv_dx) + (L[i]*ddM[j]*inv_dy*inv_dy);
        }
    }

    // Q1 Basis (Pressure)
    psi[0] = 0.25*(1-xi)*(1-eta); dpsi_dx[0] = -0.25*(1-eta)*inv_dx; dpsi_dy[0] = -0.25*(1-xi)*inv_dy;
    psi[1] = 0.25*(1+xi)*(1-eta); dpsi_dx[1] =  0.25*(1-eta)*inv_dx; dpsi_dy[1] = -0.25*(1+xi)*inv_dy;
    psi[2] = 0.25*(1+xi)*(1+eta); dpsi_dx[2] =  0.25*(1+eta)*inv_dx; dpsi_dy[2] =  0.25*(1+xi)*inv_dy;
    psi[3] = 0.25*(1-xi)*(1+eta); dpsi_dx[3] = -0.25*(1+eta)*inv_dx; dpsi_dy[3] =  0.25*(1-xi)*inv_dy;
}

// ------------------------------------------------------------------------
// MEX Function
// ------------------------------------------------------------------------
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    // Inputs: Dims, Xc, Yc, Ux, Uy, Uxn, Uyn, Uxnm1, Uynm1, P, Params
    double *dims = mxGetPr(prhs[0]);
    int Nx = (int)dims[0];
    int Ny = (int)dims[1];
    
    double *Xc = mxGetPr(prhs[1]); double *Yc = mxGetPr(prhs[2]);
    double *Ux = mxGetPr(prhs[3]); double *Uy = mxGetPr(prhs[4]);
    double *Ux_n = mxGetPr(prhs[5]); double *Uy_n = mxGetPr(prhs[6]);
    double *Ux_nm1 = mxGetPr(prhs[7]); double *Uy_nm1 = mxGetPr(prhs[8]);
    double *P  = mxGetPr(prhs[9]);
    double *params = mxGetPr(prhs[10]);

    double rho = params[0], mu = params[1], dt = params[2], CI = params[3];
    bool is_bdf2 = (bool)params[4];

    int num_elem = Nx * Ny;
    int n_nodes_u = (2*Nx+1)*(2*Ny+1);
    int n_nodes_p = (Nx+1)*(Ny+1);
    
    // --- FIX: EXACT ALLOCATION SIZE ---
    // U-U (81) + V-V (81) + U-P (36) + V-P (36) = 234 entries per element
    size_t est_nz = num_elem * 234; 
    
    plhs[0] = mxCreateDoubleMatrix(est_nz, 1, mxREAL);
    plhs[1] = mxCreateDoubleMatrix(est_nz, 1, mxREAL);
    plhs[2] = mxCreateDoubleMatrix(est_nz, 1, mxREAL);
    plhs[3] = mxCreateDoubleMatrix(2*n_nodes_u, 1, mxREAL);

    double *rows = mxGetPr(plhs[0]);
    double *cols = mxGetPr(plhs[1]);
    double *vals = mxGetPr(plhs[2]);
    double *b_supg = mxGetPr(plhs[3]);

    double alpha_t = is_bdf2 ? 1.5 : 1.0;
    double beta_n  = is_bdf2 ? 2.0 : 1.0;
    double beta_nm1= is_bdf2 ? -0.5 : 0.0;
    double time_fac_tau = is_bdf2 ? 3.0 : 2.0;

    int nx_u = 2*Nx + 1;
    int nx_p = Nx + 1;

    omp_set_num_threads(32);

    #pragma omp parallel for
    for (int e = 0; e < num_elem; e++) {
        int ex = e % Nx;
        int ey = e / Nx;
        double hx = Xc[ex+1] - Xc[ex];
        double hy = Yc[ey+1] - Yc[ey];
        double inv_dx = 2.0/hx; double inv_dy = 2.0/hy;

        // Indices
        int dofs_u[9];
        int base_x = 2*ex; int base_y = 2*ey;
        int off_x[] = {0, 2, 2, 0, 1, 2, 1, 0, 1};
        int off_y[] = {0, 0, 2, 2, 0, 1, 2, 1, 1};
        for(int k=0; k<9; k++) dofs_u[k] = (base_x + off_x[k]) + (base_y + off_y[k])*nx_u;
        
        int dofs_p[4];
        dofs_p[0] = ex + ey*nx_p;     dofs_p[1] = (ex+1) + ey*nx_p;
        dofs_p[2] = (ex+1) + (ey+1)*nx_p; dofs_p[3] = ex + (ey+1)*nx_p;

        // Values
        double ux_el[9], uy_el[9], uxn_el[9], uyn_el[9], uxnm1_el[9], uynm1_el[9];
        for(int i=0; i<9; i++) {
            ux_el[i] = Ux[dofs_u[i]]; uy_el[i] = Uy[dofs_u[i]];
            uxn_el[i] = Ux_n[dofs_u[i]]; uyn_el[i] = Uy_n[dofs_u[i]];
            uxnm1_el[i] = Ux_nm1[dofs_u[i]]; uynm1_el[i] = Uy_nm1[dofs_u[i]];
        }
        double p_el[4];
        for(int i=0; i<4; i++) p_el[i] = P[dofs_p[i]];

        // Local Storage
        double Ke_uu[9][9] = {0}; 
        double Ke_up_x[9][4] = {0}; double Ke_up_y[9][4] = {0};
        double be_x[9] = {0}; double be_y[9] = {0};

        for (int i_gp = 0; i_gp < 3; i_gp++) {
            for (int j_gp = 0; j_gp < 3; j_gp++) {
                double wJ = GW[i_gp] * GW[j_gp] * (hx*hy/4.0);
                
                double phi[9], dphi_dx[9], dphi_dy[9], lap_phi[9];
                double psi[4], dpsi_dx[4], dpsi_dy[4];
                eval_basis_all(GP[i_gp], GP[j_gp], inv_dx, inv_dy, phi, dphi_dx, dphi_dy, lap_phi, psi, dpsi_dx, dpsi_dy);

                double u=0, v=0, uh_x=0, vh_y=0, lap_u=0, lap_v=0, grad_p_x=0, grad_p_y=0;
                for(int i=0; i<9; i++) {
                    u += phi[i]*ux_el[i]; v += phi[i]*uy_el[i];
                    lap_u += lap_phi[i]*ux_el[i]; lap_v += lap_phi[i]*uy_el[i];
                    double hx_val = beta_n*uxn_el[i] + beta_nm1*uxnm1_el[i];
                    double hy_val = beta_n*uyn_el[i] + beta_nm1*uynm1_el[i];
                    uh_x += phi[i]*hx_val; vh_y += phi[i]*hy_val;
                }
                for(int i=0; i<4; i++) {
                    grad_p_x += dpsi_dx[i]*p_el[i]; grad_p_y += dpsi_dy[i]*p_el[i];
                }
                double du_dx=0, du_dy=0, dv_dx=0, dv_dy=0;
                for(int i=0; i<9; i++) {
                    du_dx+=dphi_dx[i]*ux_el[i]; du_dy+=dphi_dy[i]*ux_el[i];
                    dv_dx+=dphi_dx[i]*uy_el[i]; dv_dy+=dphi_dy[i]*uy_el[i];
                }

                double vel_mag = sqrt(u*u+v*v) + 1e-12;
                double hk_inv2 = pow(2.0/hx, 4) + pow(2.0/hy, 4);
                double inv2 = pow(time_fac_tau/dt, 2) + pow(rho*2.0*vel_mag/sqrt(hx*hy), 2) + pow(CI*mu,2)*9.0*hk_inv2;
                double tau = 1.0/sqrt(inv2 + 1e-15);

                double R_strong_x = (rho*alpha_t/dt)*u + rho*(u*du_dx+v*du_dy) + grad_p_x - mu*lap_u - (rho/dt)*uh_x;
                double R_strong_y = (rho*alpha_t/dt)*v + rho*(u*dv_dx+v*dv_dy) + grad_p_y - mu*lap_v - (rho/dt)*vh_y;
                double R_gal_x = rho*(u*du_dx+v*du_dy);
                double R_gal_y = rho*(u*dv_dx+v*dv_dy);

                for(int i=0; i<9; i++) {
                    double w_supg = tau * (u*dphi_dx[i] + v*dphi_dy[i]);
                    be_x[i] -= wJ * (phi[i]*R_gal_x + w_supg*R_strong_x);
                    be_y[i] -= wJ * (phi[i]*R_gal_y + w_supg*R_strong_y);

                    for(int j=0; j<9; j++) {
                        double u_grad_phi = u*dphi_dx[j] + v*dphi_dy[j];
                        double op_strong = (rho*alpha_t/dt)*phi[j] + rho*u_grad_phi - mu*lap_phi[j];
                        Ke_uu[i][j] += wJ * (phi[i]*(rho*u_grad_phi) + w_supg*op_strong);
                    }
                    for(int j=0; j<4; j++) {
                        Ke_up_x[i][j] += wJ * w_supg * dpsi_dx[j];
                        Ke_up_y[i][j] += wJ * w_supg * dpsi_dy[j];
                    }
                }
            }
        }

        // --- Fill Triplets (Exact Stride 234) ---
        long long offset = (long long)e * 234; 
        int cnt = 0;
        
        // 1. U-U (81)
        for(int r=0; r<9; r++) {
            #pragma omp atomic
            b_supg[dofs_u[r]] += be_x[r];
            for(int c=0; c<9; c++) {
                rows[offset+cnt] = (double)(dofs_u[r]+1); cols[offset+cnt] = (double)(dofs_u[c]+1); vals[offset+cnt] = Ke_uu[r][c]; cnt++;
            }
        }
        // 2. V-V (81)
        for(int r=0; r<9; r++) {
            #pragma omp atomic
            b_supg[n_nodes_u+dofs_u[r]] += be_y[r];
            for(int c=0; c<9; c++) {
                rows[offset+cnt] = (double)(n_nodes_u+dofs_u[r]+1); cols[offset+cnt] = (double)(n_nodes_u+dofs_u[c]+1); vals[offset+cnt] = Ke_uu[r][c]; cnt++;
            }
        }
        // 3. U-P (36)
        for(int r=0; r<9; r++) {
            for(int c=0; c<4; c++) {
                rows[offset+cnt] = (double)(dofs_u[r]+1); cols[offset+cnt] = (double)(2*n_nodes_u+dofs_p[c]+1); vals[offset+cnt] = Ke_up_x[r][c]; cnt++;
            }
        }
        // 4. V-P (36)
        for(int r=0; r<9; r++) {
            for(int c=0; c<4; c++) {
                rows[offset+cnt] = (double)(n_nodes_u+dofs_u[r]+1); cols[offset+cnt] = (double)(2*n_nodes_u+dofs_p[c]+1); vals[offset+cnt] = Ke_up_y[r][c]; cnt++;
            }
        }
    }
}