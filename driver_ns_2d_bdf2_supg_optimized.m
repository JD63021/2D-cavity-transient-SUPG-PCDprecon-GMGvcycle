function driver_ns_2d_bdf2_supg_optimized()
% Q2-Q1 Transient Navier-Stokes on [0,2]^2 (Lid Driven Cavity)
% NOW WITH BDF2 TIME STEPPING (BDF1 for first step)
clear; clc;

%% ---------------- User Parameters ----------------
Re_book = 10000;          
L_domain = 1;           
mu = L_domain / Re_book; 
rho = 1.0;

% Time Stepping
T_final = 1;
dt = 0.1;               
time_steps = ceil(T_final/dt);

% Output
output_stride = max(1, floor(time_steps / 50));
pvd_filename = sprintf('ns_2d_opt_bdf2_Re%d.pvd', Re_book);
pvd_data = {};

% Grid
Nx = 16; Ny = 16;                 

% Stabilization
CI = 4;                 
gamma_gd = 0*mu; 

% Solver Tolerances
maxPicard = 50; 
omega = 1.0;            
restart = 1000; maxit = 1000; 

% --- Tolerances Displayed ---
tolPicardAbs = 1e-8;  
tolPicardRel = 1e-6;  
tol_gmres_base = 1e-3;

fprintf('--- 2D NS Optimized Assembly (BDF2 / PCD) ---\n');
fprintf('Grid: %dx%d | dt: %.4f | Re: %d\n', Nx, Ny, dt, Re_book);

%% ---------------- 1. Grid & FEM Setup ----------------
[mesh, fem] = setup_grid_and_fem(Nx, Ny, L_domain);
% Global sizing
Nn = mesh.Nn; Np = mesh.Np; ndof = fem.ndof;

% Initial Condition
Ux = zeros(mesh.nx, mesh.ny);
Uy = zeros(mesh.nx, mesh.ny);
Pp = zeros(Nx+1, Ny+1);

% BC Masks
[vel_mask, valUx, valUy, vel_dofs, p_pin] = setup_bcs(mesh);
Ux(vel_mask) = valUx(vel_mask); 
Uy(vel_mask) = valUy(vel_mask);

% Store previous time steps (Need n and n-1 for BDF2)
Ux_n = Ux; Uy_n = Uy;
Ux_nm1 = Ux; Uy_nm1 = Uy; % For BDF2 startup

%% ---------------- 2. PRE-ASSEMBLY (The Linear Part) ----------------
fprintf('>> Pre-assembling static linear matrices...\n');
[K_static, M_global, Mp, Kp, Rup] = assemble_static_linear_parts(mesh, fem, mu, gamma_gd);

% Pre-calculate Mass Block for Time Stepping
M_bdf_global = blkdiag(M_global, M_global, sparse(Np,Np));

%% ---------------- 3. Time Loop ----------------
total_gmres_iters = 0;
time = 0; frame_count = 0;

for ts = 1:time_steps
    time = time + dt;
    
    % --- BDF Logic Switch ---
    if ts == 1
        % BDF1 (Backward Euler) for the first step
        is_bdf2 = false;
        alpha_t = 1.0;      % Coefficient for u_{n+1}
        beta_n  = 1.0;      % Coefficient for u_{n}
        beta_nm1 = 0.0;     % Coefficient for u_{n-1}
        fprintf('\n=== Time Step %d / %d (t=%.3f) [BDF1 Startup] ===\n', ts, time_steps, time);
    else
        % BDF2 for subsequent steps
        is_bdf2 = true;
        alpha_t = 1.5;      % 3/2
        beta_n  = 2.0;      % 4/2
        beta_nm1 = -0.5;    % -1/2
        fprintf('\n=== Time Step %d / %d (t=%.3f) [BDF2] ===\n', ts, time_steps, time);
    end
    
    % Update Linear LHS based on BDF coefficients
    % LHS = K_static + (alpha_t * rho / dt) * M
    K_linear_step = K_static + (alpha_t * rho / dt) * M_bdf_global;
    
    % Construct History Vector for RHS
    % RHS_hist = (rho/dt) * M * ( beta_n * u_n + beta_nm1 * u_nm1 )
    u_n_vec = [Ux_n(:); Uy_n(:)];
    u_nm1_vec = [Ux_nm1(:); Uy_nm1(:)];
    
    hist_vec = beta_n * u_n_vec + beta_nm1 * u_nm1_vec;
    b_history_lin = (rho / dt) * (M_bdf_global * [hist_vec; zeros(Np,1)]); 
    
    % Newton/Picard Loop
    res_0 = 1.0; 
    
    for it = 1:maxPicard
        
        u_curr_vec = [Ux(:); Uy(:); Pp(:)];
        
        % A. Assembly: Nonlinear & SUPG
        % Pass is_bdf2 flag and n-1 history
        [K_nl, b_supg] = assemble_nonlinear_supg(mesh, fem, Ux, Uy, Ux_n, Uy_n, Ux_nm1, Uy_nm1, ...
                                                 rho, mu, dt, CI, gamma_gd, is_bdf2);
        
        % B. Combine
        K = K_linear_step + K_nl;
        b = b_history_lin + b_supg;
        
        % C. Apply BCs
        [K, b] = apply_boundary_conditions(K, b, vel_dofs, valUx, valUy, p_pin, mesh, fem);
        
        % D. Residual Check
        res_norm = norm(K * u_curr_vec - b);
        
        if it == 1
            res_0 = res_norm;
            rel_err = 1.0;
        else
            rel_err = res_norm / (res_0 + 1e-20);
        end
        
        fprintf('   Iter %d | Abs: %.3e | Rel: %.3e', it, res_norm, rel_err);
        
        if res_norm < tolPicardAbs || rel_err < tolPicardRel
            fprintf(' -> Converged.\n'); 
            break; 
        end
        
        % E. Preconditioner Build (Pass is_bdf2 for tau calculation)
        [Mfun, ~] = make_pcd_2d_supg_gmg(K, Kp, Mp, Rup, Ux, Uy, mesh, fem, mu, p_pin, rho, CI, dt, is_bdf2);
        
        % F. Solve
        x0 = u_curr_vec;
        tol_gmres = max(1e-12, tol_gmres_base * res_norm);
        [U_gmres, ~, relres, iter] = gmres(K, b, restart, tol_gmres, maxit, Mfun, [], x0);
        its = (iter(1)-1)*restart + iter(2);
        total_gmres_iters = total_gmres_iters + its;
        fprintf(' | GMRES: %d (%.1e)\n', its, relres);
        
        % Update
        U_new = (1-omega)*u_curr_vec + omega*U_gmres;
        Ux = reshape(U_new(fem.dof_u), mesh.nx, mesh.ny);
        Uy = reshape(U_new(fem.dof_v), mesh.nx, mesh.ny);
        Pp = reshape(U_new(fem.dof_p), Nx+1, Ny+1);
    end
    
    % Update History for BDF2
    Ux_nm1 = Ux_n; Uy_nm1 = Uy_n; % Shift n -> n-1
    Ux_n = Ux;     Uy_n = Uy;     % Shift current -> n
    
    if mod(ts, output_stride) == 0 || ts == time_steps
        frame_count = frame_count + 1;
        save_vtu_output_2d(Ux, Uy, Pp, mesh, Re_book, frame_count);
        pvd_data{end+1} = struct('time', time, 'file', sprintf('nst_2d_opt_bdf2_Re%d_%04d.vtu', Re_book, frame_count));
    end
end
write_pvd(pvd_filename, pvd_data);
end

%% ========================================================================
%% PART A: STATIC LINEAR ASSEMBLY
%% ========================================================================
function [K_static, M_global, Mp, Kp, Rup] = assemble_static_linear_parts(mesh, fem, mu, gamma_gd)
    Nx = mesh.Nx; Ny = mesh.Ny;
    M2 = fem.M2; K2 = fem.K2; GT2 = fem.GT2; G2 = fem.G2;
    M21 = fem.M21; G21 = fem.G21; M12 = fem.M12; G12 = fem.G12;
    M1 = fem.M1; K1 = fem.K1;
    ndof = fem.ndof; Nn = mesh.Nn; Np = mesh.Np;
    
    est_nnz = ndof * 60;
    K_static = spalloc(ndof, ndof, est_nnz);
    M_global = spalloc(Nn, Nn, Nn*9);
    
    % PCD Matrices
    Mp  = spalloc(Np,Np, Np*9);
    Kp  = spalloc(Np,Np, Np*9);
    Rup = spalloc(Np,Nn, Np*9); 
    
    for ey = 1:Ny
        hy = mesh.Yc(ey+1) - mesh.Yc(ey); 
        for ex = 1:Nx
            hx = mesh.Xc(ex+1) - mesh.Xc(ex); 
            
            [NlocV, NlocP] = get_local_dofs(ex, ey, mesh);
            dUx = NlocV; dUy = Nn + NlocV; dP = 2*Nn + NlocP;
            
            % 1. Mass
            Mxx = kron(M2, M2) * (hx*hy);
            M_global(NlocV, NlocV) = M_global(NlocV, NlocV) + Mxx;
            
            % 2. Viscous Diffusion
            Kxx = kron(M2, K2) * (hy/hx);
            Kyy = kron(K2, M2) * (hx/hy);
            Kvisc = mu * (Kxx + Kyy);
            
            % 3. Grad-Div
            Kgd_xx = gamma_gd * (hy/hx) * kron(M2, K2);
            Kgd_yy = gamma_gd * (hx/hy) * kron(K2, M2);
            Kgd_xy = gamma_gd * kron(GT2, G2); 
            Kgd_yx = gamma_gd * kron(G2, GT2);
            
            K_static(dUx,dUx) = K_static(dUx,dUx) + Kvisc + Kgd_xx;
            K_static(dUy,dUy) = K_static(dUy,dUy) + Kvisc + Kgd_yy;
            K_static(dUx,dUy) = K_static(dUx,dUy) + Kgd_xy;
            K_static(dUy,dUx) = K_static(dUy,dUx) + Kgd_yx;
            
            % 4. Pressure-Velocity Coupling
            Kxp_e = - (hy) * kron(M21, G21);
            Kyp_e = - (hx) * kron(G21, M21);
            
            Kcx_e = (hy) * kron(M12, G12);
            Kcy_e = (hx) * kron(G12, M12);
            
            K_static(dUx,dP) = K_static(dUx,dP) + Kxp_e; 
            K_static(dUy,dP) = K_static(dUy,dP) + Kyp_e; 
            K_static(dP,dUx) = K_static(dP,dUx) + Kcx_e; 
            K_static(dP,dUy) = K_static(dP,dUy) + Kcy_e; 
            
            % 5. PCD Helper Matrices
            Mp_e = (hx*hy) * kron(M1, M1);
            Mp(NlocP, NlocP) = Mp(NlocP, NlocP) + Mp_e;
            
            Kpx = kron(M1, K1) * (hy/hx);
            Kpy = kron(K1, M1) * (hx/hy);
            Kp(NlocP, NlocP) = Kp(NlocP, NlocP) + (Kpx + Kpy);
            
            Rup_e = (hx*hy) * kron(M12, M12);
            Rup(NlocP, NlocV) = Rup(NlocP, NlocV) + Rup_e;
        end
    end
end

%% ========================================================================
%% PART B: DYNAMIC NONLINEAR ASSEMBLY (BDF2 Compatible)
%% ========================================================================
function [K_nl, b_supg] = assemble_nonlinear_supg(mesh, fem, Ux, Uy, Ux_n, Uy_n, Ux_nm1, Uy_nm1, ...
                                                 rho, mu, dt, CI, gamma_gd, is_bdf2)
    Nx = mesh.Nx; Ny = mesh.Ny;
    Nn = mesh.Nn; ndof = fem.ndof; 
    gw = fem.gw; ng = numel(gw);
    Ph2=fem.Ph2; DPh2=fem.DPh2; DDPh2=fem.DDPh2;
    Ph1=fem.Ph1; DPh1=fem.DPh1;
    
    % BDF Coefficients setup
    if is_bdf2
        time_fac_tau = 3.0; % User specified: (3/dt)^2
        alpha_t = 1.5;
        beta_n = 2.0;
        beta_nm1 = -0.5;
    else
        time_fac_tau = 2.0; % User specified: (2/dt)^2
        alpha_t = 1.0;
        beta_n = 1.0;
        beta_nm1 = 0.0;
    end
    
    est_nnz = ndof * 40;
    K_nl = spalloc(ndof, ndof, est_nnz);
    b_supg = zeros(ndof, 1);
    
    for ey = 1:Ny
        hy = mesh.Yc(ey+1) - mesh.Yc(ey); 
        for ex = 1:Nx
            hx = mesh.Xc(ex+1) - mesh.Xc(ex); 
            
            [NlocV, NlocP] = get_local_dofs(ex, ey, mesh);
            dUx=NlocV; dUy=Nn+NlocV; dP=2*Nn+NlocP;
            
            Ux_loc = reshape(Ux(NlocV),3,3); Uy_loc = reshape(Uy(NlocV),3,3);
            Ux_n_loc = reshape(Ux_n(NlocV),3,3); Uy_n_loc = reshape(Uy_n(NlocV),3,3);
            Ux_nm1_loc = reshape(Ux_nm1(NlocV),3,3); Uy_nm1_loc = reshape(Uy_nm1(NlocV),3,3);
            
            h_iso = sqrt(hx * hy); 
            u_mag = sqrt(mean(Ux_loc(:).^2 + Uy_loc(:).^2)) + 1e-12;
            
            % --- TAU CALCULATION with BDF modification ---
            inv2  = (time_fac_tau/dt)^2 + (rho*(2*u_mag/h_iso))^2 + (CI^2)*(mu^2)*((2/hx)^4 + (2/hy)^4);
            tau_supg = 1.0/sqrt(inv2 + eps);
            
            Ke_adv = zeros(9,9); 
            Ke_supg_adv = zeros(9,9); Ke_supg_diff = zeros(9,9); Ke_supg_time = zeros(9,9);
            be_supg_time_x = zeros(9,1); be_supg_time_y = zeros(9,1);
            Kx_supg_p = zeros(9,4); Ky_supg_p = zeros(9,4);
            
            for gy = 1:ng
              py2 = Ph2(:,gy); dpy2 = DPh2(:,gy); ddpy2 = DDPh2(:,gy);
              py1 = Ph1(:,gy); dpy1 = DPh1(:,gy);
              for gx = 1:ng
                px2 = Ph2(:,gx); dpx2 = DPh2(:,gx); ddpx2 = DDPh2(:,gx);
                px1 = Ph1(:,gx); dpx1 = DPh1(:,gx);
                
                wJ = gw(gx)*gw(gy) * hx*hy;
                
                val_u = 0; val_v = 0;
                for j=1:3, for i=1:3
                   b = px2(i)*py2(j);
                   val_u = val_u + Ux_loc(i,j)*b;
                   val_v = val_v + Uy_loc(i,j)*b;
                end, end
                
                Px = (px2*px2.'); Py = (py2*py2.');
                Dkx = (px2*dpx2.'); Dky = (py2*dpy2.');
                
                % 1. Advection
                MatAdv = (val_u/hx) * kron(Py, Dkx) + (val_v/hy) * kron(Dky, Px);
                Ke_adv = Ke_adv + rho*wJ * MatAdv;
                
                % 2. SUPG Terms
                dNx_vec = kron(py2, dpx2); dNy_vec = kron(dpy2, px2);
                L_supg = tau_supg * ( (val_u/hx)*dNx_vec + (val_v/hy)*dNy_vec );
                
                % a. Advection Residual
                Radv = rho * ( (val_u/hx)*dNx_vec + (val_v/hy)*dNy_vec );
                Ke_supg_adv  = Ke_supg_adv  + wJ * (L_supg * Radv.');
                
                % b. Viscous Residual
                ddNx_vec = kron(py2, ddpx2); ddNy_vec = kron(ddpy2, px2); 
                Lap_vec  = (1/hx^2)*ddNx_vec + (1/hy^2)*ddNy_vec;
                Ke_supg_diff = Ke_supg_diff + wJ * (mu) * (L_supg * Lap_vec.');
                
                % c. Pressure Residual
                Gxp_Q1 = -(1/hx)*kron(py1, dpx1);
                Gyp_Q1 = -(1/hy)*kron(dpy1, px1);
                
                Kx_supg_p = Kx_supg_p + wJ * (L_supg * Gxp_Q1.');
                Ky_supg_p = Ky_supg_p + wJ * (L_supg * Gyp_Q1.');
                
                % d. Time Term (BDF2/BDF1)
                % Residual Time Part ~ rho * (alpha*u - beta_n*u_n - beta_nm1*u_nm1)/dt
                N_vec = kron(py2, px2);
                % LHS Contribution (alpha_t * u)
                Ke_supg_time = Ke_supg_time + wJ * (rho * alpha_t/dt) * (L_supg * N_vec.');
                
                % RHS Contribution (History terms)
                val_un_x = 0; val_un_y = 0;
                val_unm1_x = 0; val_unm1_y = 0;
                idx_flat = 1;
                for j=1:3,for i=1:3
                     b = px2(i)*py2(j);
                     val_un_x = val_un_x + Ux_n_loc(idx_flat)*b;
                     val_un_y = val_un_y + Uy_n_loc(idx_flat)*b;
                     val_unm1_x = val_unm1_x + Ux_nm1_loc(idx_flat)*b;
                     val_unm1_y = val_unm1_y + Uy_nm1_loc(idx_flat)*b;
                     idx_flat = idx_flat+1;
                end,end
                
                % Form the history scalar: beta_n * u_n + beta_nm1 * u_nm1
                h_val_x = beta_n * val_un_x + beta_nm1 * val_unm1_x;
                h_val_y = beta_n * val_un_y + beta_nm1 * val_unm1_y;
                
                be_supg_time_x = be_supg_time_x + wJ * (rho/dt) * h_val_x * L_supg;
                be_supg_time_y = be_supg_time_y + wJ * (rho/dt) * h_val_y * L_supg;
              end
            end
            
            Ke_total_vel = Ke_adv + Ke_supg_adv + Ke_supg_diff + Ke_supg_time;
            
            K_nl(dUx,dUx) = K_nl(dUx,dUx) + Ke_total_vel;
            K_nl(dUy,dUy) = K_nl(dUy,dUy) + Ke_total_vel;
            
            K_nl(dUx,dP) = K_nl(dUx,dP) + Kx_supg_p; 
            K_nl(dUy,dP) = K_nl(dUy,dP) + Ky_supg_p; 
            
            b_supg(dUx) = b_supg(dUx) + be_supg_time_x;
            b_supg(dUy) = b_supg(dUy) + be_supg_time_y;
        end
    end
end

%% ========================================================================
%% HELPER FUNCTIONS
%% ========================================================================
function [K, b] = apply_boundary_conditions(K, b, vel_dofs, valUx, valUy, p_pin, mesh, fem)
    ndof = fem.ndof; Nn = mesh.Nn;
    Ux_rows = vel_dofs; Uy_rows = Nn + vel_dofs;
    prow = 2*Nn + p_pin;
    
    rows_to_clear = [Ux_rows; Uy_rows; prow];
    K(rows_to_clear, :) = 0;
    K = K + sparse(rows_to_clear, rows_to_clear, 1, ndof, ndof);
    
    b(Ux_rows) = valUx(vel_dofs);
    b(Uy_rows) = valUy(vel_dofs);
    b(prow)    = 0;
end

function [NlocV, NlocP] = get_local_dofs(ex, ey, mesh)
    nx = mesh.nx; 
    ix = [2*ex-1, 2*ex, 2*ex+1]; iy = [2*ey-1, 2*ey, 2*ey+1];
    [II,JJ] = ndgrid(ix,iy); 
    NlocV = II(:) + (JJ(:)-1)*nx;
    
    Jx = [ex, ex+1]; Jy = [ey, ey+1];
    [IIp,JJp] = ndgrid(Jx,Jy); 
    NlocP = IIp(:) + (JJp(:)-1)*(mesh.Nx+1);
end

function [mesh, fem] = setup_grid_and_fem(Nx, Ny, L_domain)
    mesh.Nx=Nx; mesh.Ny=Ny;
    mesh.Xc = tanh_grid_range(Nx+1, 0, L_domain, 2); 
    mesh.Yc = tanh_grid_range(Ny+1, 0, L_domain, 2);
    nx = 2*Nx + 1;  ny = 2*Ny + 1;
    mesh.nx=nx; mesh.ny=ny;
    
    xv = zeros(1,nx); yv = zeros(1,ny);
    for ex=1:Nx, xv(2*ex-1)=mesh.Xc(ex); xv(2*ex)=0.5*(mesh.Xc(ex)+mesh.Xc(ex+1)); end, xv(end)=mesh.Xc(end);
    for ey=1:Ny, yv(2*ey-1)=mesh.Yc(ey); yv(2*ey)=0.5*(mesh.Yc(ey)+mesh.Yc(ey+1)); end, yv(end)=mesh.Yc(end);
    mesh.xv=xv; mesh.yv=yv;
    
    mesh.Nn = nx*ny;                  
    mesh.Np = (Nx+1)*(Ny+1);      
    fem.ndof = 2*mesh.Nn + mesh.Np; 
    fem.dof_u = 1:mesh.Nn; fem.dof_v = mesh.Nn+1:2*mesh.Nn; 
    fem.dof_p = 2*mesh.Nn+1:fem.ndof;
    
    phi2  = @(xi) [ 2*xi.^2 - 3*xi + 1 ; 4*xi - 4*xi.^2 ; 2*xi.^2 - xi ];
    dphi2 = @(xi) [ 4*xi - 3 ; 4 - 8*xi ; 4*xi - 1 ];
    ddphi2= @(xi) [ 4 ; -8 ; 4 ] .* ones(1,numel(xi)); 
    phi1  = @(xi) [1 - xi ; xi];
    dphi1 = @(xi) [-ones(1,numel(xi)); ones(1,numel(xi))];
    
    t  = [-sqrt(3/5), 0, sqrt(3/5)]; w  = [5/9, 8/9, 5/9];
    gp = 0.5*(t+1);   gw = 0.5*w; fem.gw = gw;
    fem.Ph2=phi2(gp); fem.DPh2=dphi2(gp); fem.DDPh2=ddphi2(gp);
    fem.Ph1=phi1(gp); fem.DPh1=dphi1(gp);
    
    Ph2=fem.Ph2; DPh2=fem.DPh2; Ph1=fem.Ph1; DPh1=fem.DPh1;
    M2=zeros(3); K2=zeros(3); G2=zeros(3); GT2=zeros(3);
    for g=1:3, M2=M2+(Ph2(:,g)*Ph2(:,g)')*gw(g); K2=K2+(DPh2(:,g)*DPh2(:,g)')*gw(g);
               G2=G2+(Ph2(:,g)*DPh2(:,g)')*gw(g); GT2=GT2+(DPh2(:,g)*Ph2(:,g)')*gw(g); end
    M1=zeros(2); K1=zeros(2);
    for g=1:3, M1=M1+(Ph1(:,g)*Ph1(:,g)')*gw(g); K1=K1+(DPh1(:,g)*DPh1(:,g)')*gw(g); end
    M21=zeros(3,2); G21=zeros(3,2); M12=zeros(2,3); G12=zeros(2,3);
    for g=1:3, M21=M21+(Ph2(:,g)*Ph1(:,g)')*gw(g); G21=G21+(Ph2(:,g)*DPh1(:,g)')*gw(g);
               M12=M12+(Ph1(:,g)*Ph2(:,g)')*gw(g); G12=G12+(Ph1(:,g)*DPh2(:,g)')*gw(g); end
               
    fem.M2=M2; fem.K2=K2; fem.G2=G2; fem.GT2=GT2; fem.M1=M1; fem.K1=K1;
    fem.M21=M21; fem.G21=G21; fem.M12=M12; fem.G12=G12;
end

function [vel_mask, valUx, valUy, vel_dofs, p_pin] = setup_bcs(mesh)
    nx=mesh.nx; ny=mesh.ny;
    [Ix, Iy] = ndgrid(1:nx, 1:ny);
    nodes = Ix + (Iy-1)*nx;
    
    left   = nodes(1, :);      right = nodes(end, :);
    bottom = nodes(:, 1);      top   = nodes(:, end);
    
    vel_mask = false(mesh.Nn,1);
    valUx = zeros(mesh.Nn,1); valUy = zeros(mesh.Nn,1);
    
    noslip = unique([left(:); right(:); bottom(:)]);
    vel_mask(noslip) = true;
    vel_mask(top) = true;
    valUx(top) = 1.0; 
    
    vel_dofs = find(vel_mask);
    p_pin = sub2ind([mesh.Nx+1, mesh.Ny+1], round(mesh.Nx/2)+1, round(mesh.Ny/2)+1);
end

function x = tanh_grid_range(n, min_val, max_val, beta)
    s = linspace(0,1,n); if beta <= 0, xi = s; else, xi = 0.5*(1 + tanh(beta*(2*s-1))/tanh(beta)); end
    x = min_val + (max_val - min_val) * xi;
end
