function driver_ns_2d_bdf2_supg_optimized()
% Q2-Q1 Transient Navier-Stokes on [0,2]^2 (Lid Driven Cavity)
% Verified for Re=400.
% NOW WITH BDF2 TIME STEPPING (BDF1 for first step)
clear; clc;

%% ---------------- User Parameters ----------------
Re_book = 10000;          
L_domain = 1;           
mu = L_domain / Re_book; 
rho = 1.0;

% Time Stepping
T_final = 1000;
dt = 0.1;               
time_steps = ceil(T_final/dt);

% Output
output_stride = 1; %max(1, floor(time_steps / 100));
pvd_filename = sprintf('ns_2d_opt_bdf2_Re%d.pvd', Re_book);

% Grid
Nx = 64; Ny = 64;                 

% Stabilization
CI = 4;                 
gamma_gd = 0*mu; 

% Solver Tolerances
maxPicard = 50; 
omega = 1.0;            
restart = 1000; maxit = 1000; 
tolPicardAbs = 1e-8;  
tolPicardRel = 1e-6;  
tol_gmres_base = 1e-3;

% --- Restart Configuration ---
use_restart = true;              % Set to true to resume
checkpoint_file = 'checkpoint_ns_2d.mat';

fprintf('--- 2D NS Optimized Assembly (BDF2 / PCD) ---\n');
fprintf('Grid: %dx%d | dt: %.4f | Re: %d\n', Nx, Ny, dt, Re_book);

%% ---------------- 1. Grid & FEM Setup ----------------
[mesh, fem] = setup_grid_and_fem(Nx, Ny, L_domain);
% Global sizing
Nn = mesh.Nn; Np = mesh.Np; ndof = fem.ndof;

% BC Masks
[vel_mask, valUx, valUy, vel_dofs, p_pin] = setup_bcs(mesh);

%% ---------------- 2. Initialization / Restart Logic ----------------
if use_restart && isfile(checkpoint_file)
    fprintf('>> Loading restart file: %s ...\n', checkpoint_file);
    load(checkpoint_file, 'Ux', 'Uy', 'Pp', 'Ux_n', 'Uy_n', 'Ux_nm1', 'Uy_nm1', ...
                          'time', 'last_ts', 'frame_count', 'pvd_data');
    start_step = last_ts + 1;
    fprintf('   Resuming from Time Step %d (t=%.3f)\n', start_step, time);
else
    if use_restart
        fprintf('>> Restart requested but file not found. Starting from scratch.\n');
    end
    % Initial Condition
    Ux = zeros(mesh.nx, mesh.ny);
    Uy = zeros(mesh.nx, mesh.ny);
    Pp = zeros(Nx+1, Ny+1);
    
    Ux(vel_mask) = valUx(vel_mask); 
    Uy(vel_mask) = valUy(vel_mask);
    
    % Store previous time steps (Need n and n-1 for BDF2)
    Ux_n = Ux; Uy_n = Uy;
    Ux_nm1 = Ux; Uy_nm1 = Uy; % For BDF2 startup
    
    time = 0; 
    frame_count = 0;
    start_step = 1;
    pvd_data = {};
end

%% ---------------- 3. PRE-ASSEMBLY (The Linear Part) ----------------
fprintf('>> Pre-assembling static linear matrices...\n');
[K_static, M_global, Mp, Kp, Rup] = assemble_static_linear_parts(mesh, fem, mu, gamma_gd);
% Pre-calculate Mass Block for Time Stepping
M_bdf_global = blkdiag(M_global, M_global, sparse(Np,Np));

%% ---------------- 4. Time Loop ----------------
total_gmres_iters = 0;

for ts = start_step:time_steps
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
        
        % if res_norm < tolPicardAbs && rel_err < tolPicardRel
        %     fprintf(' -> Converged.\n'); 
        %     break; 
        % end
        if res_norm < 1e-8
    fprintf(' -> Converged (Absolute Tol met).\n');
    break;
end

% 2. Standard check (but guard against extremely small res_0)
if res_norm < tolPicardAbs && rel_err < tolPicardRel
     fprintf(' -> Converged (Rel Tol met).\n'); 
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
        % U_gmres = K\b;
        
        % Update
        U_new = (1-omega)*u_curr_vec + omega*U_gmres;
        Ux = reshape(U_new(fem.dof_u), mesh.nx, mesh.ny);
        Uy = reshape(U_new(fem.dof_v), mesh.nx, mesh.ny);
        Pp = reshape(U_new(fem.dof_p), Nx+1, Ny+1);
    end
    
    % Update History for BDF2
    Ux_nm1 = Ux_n; Uy_nm1 = Uy_n; % Shift n -> n-1
    Ux_n = Ux;     Uy_n = Uy;     % Shift current -> n
    
    % Checkpoint and Output
    if mod(ts, output_stride) == 0 || ts == time_steps
        frame_count = frame_count + 1;
        
        % 1. Write VTU
        save_vtu_output_2d(Ux, Uy, Pp, mesh, Re_book, frame_count);
        pvd_data{end+1} = struct('time', time, 'file', sprintf('nst_2d_opt_bdf2_Re%d_%04d.vtu', Re_book, frame_count));
        
        % 2. Save Checkpoint (Atomic save ideally, but simple save here)
        last_ts = ts;
        save(checkpoint_file, 'Ux', 'Uy', 'Pp', 'Ux_n', 'Uy_n', 'Ux_nm1', 'Uy_nm1', ...
                              'time', 'last_ts', 'frame_count', 'pvd_data');
        fprintf('   >> Checkpoint saved to %s\n', checkpoint_file);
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
%% ========================================================================
%% PART B: DYNAMIC NONLINEAR ASSEMBLY (Optimized MEX)
%% ========================================================================
function [K_nl, b_supg] = assemble_nonlinear_supg(mesh, fem, Ux, Uy, Ux_n, Uy_n, Ux_nm1, Uy_nm1, ...
                                                 rho, mu, dt, CI, gamma_gd, is_bdf2)
    % Unpack strictly necessary arrays for MEX
    Nx = mesh.Nx; Ny = mesh.Ny;
    Xc = mesh.Xc; Yc = mesh.Yc;
    gw = fem.gw;
    Ph2 = fem.Ph2; DPh2 = fem.DPh2; DDPh2 = fem.DDPh2;
    Ph1 = fem.Ph1; DPh1 = fem.DPh1;
    
    % Ensure types are double for MEX
    is_bdf2_dbl = double(is_bdf2); 
    
    % CALL MEX
    % Note: 22 arguments passed.
    [rows, cols, vals, b_supg] = ns_assembly_mex(Nx, Ny, Xc, Yc, ...
        Ux, Uy, Ux_n, Uy_n, Ux_nm1, Uy_nm1, ...
        gw, Ph2, DPh2, DDPh2, Ph1, DPh1, ...
        rho, mu, dt, CI, gamma_gd, is_bdf2_dbl);
    
    % Assembly Sparse Matrix from Triplets
    % MATLAB's sparse command automatically sums duplicate entries, 
    % effectively finishing the assembly.
    K_nl = sparse(rows, cols, vals, fem.ndof, fem.ndof);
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

% function save_vtu_output_2d(Ux, Uy, Pp, mesh, Re, frame)
%     [X_mesh, Y_mesh] = ndgrid(mesh.xv, mesh.yv);
%     Z_mesh = zeros(size(X_mesh));
%     points = [X_mesh(:), Y_mesh(:), Z_mesh(:)];
% 
%     xp_vec = mesh.xv(1:2:end); yp_vec = mesh.yv(1:2:end);
%     P_interp = interpn(xp_vec, yp_vec, Pp, X_mesh, Y_mesh, 'linear');
% 
%     fields.velocity = [Ux(:), Uy(:), zeros(numel(Ux),1)];
%     fields.pressure = P_interp(:);
% 
%     [I_m, J_m] = ndgrid(1:mesh.nx-1, 1:mesh.ny-1);
%     idx_m = @(i,j) i + (j-1)*mesh.nx;
%     n1=idx_m(I_m,J_m); n2=idx_m(I_m+1,J_m); n3=idx_m(I_m+1,J_m+1); n4=idx_m(I_m,J_m+1);
%     conn = [n1(:), n2(:), n3(:), n4(:)] - 1;
% 
%     fname = sprintf('nst_2d_opt_bdf2_Re%d_%04d.vtu', Re, frame);
%     write_vtu_quad(fname, points, conn, fields);
% end
% 
% function write_vtu_quad(filename, points, conn, fields)
%     n_pts = size(points,1); n_cells = size(conn,1);
%     fid = fopen(filename, 'w');
%     fprintf(fid, '<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">\n');
%     fprintf(fid, '  <UnstructuredGrid>\n');
%     fprintf(fid, '    <Piece NumberOfPoints="%d" NumberOfCells="%d">\n', n_pts, n_cells);
%     fprintf(fid, '      <Points>\n        <DataArray type="Float32" NumberOfComponents="3" format="ascii">\n');
%     fprintf(fid, '          %.6f %.6f %.6f\n', points');
%     fprintf(fid, '        </DataArray>\n      </Points>\n');
%     fprintf(fid, '      <Cells>\n        <DataArray type="Int32" Name="connectivity" format="ascii">\n');
%     fprintf(fid, '          %d %d %d %d\n', conn');
%     fprintf(fid, '        </DataArray>\n        <DataArray type="Int32" Name="offsets" format="ascii">\n');
%     fprintf(fid, '          %d\n', (4:4:4*n_cells));
%     fprintf(fid, '        </DataArray>\n        <DataArray type="UInt8" Name="types" format="ascii">\n');
%     fprintf(fid, '          %d\n', 9*ones(1,n_cells)); 
%     fprintf(fid, '        </DataArray>\n      </Cells>\n');
%     fprintf(fid, '      <PointData Scalars="pressure" Vectors="velocity">\n');
%     fprintf(fid, '        <DataArray type="Float32" Name="velocity" NumberOfComponents="3" format="ascii">\n');
%     fprintf(fid, '          %.6f %.6f %.6f\n', fields.velocity');
%     fprintf(fid, '        </DataArray>\n');
%     fprintf(fid, '        <DataArray type="Float32" Name="pressure" format="ascii">\n');
%     fprintf(fid, '          %.6f\n', fields.pressure');
%     fprintf(fid, '        </DataArray>\n      </PointData>\n');
%     fprintf(fid, '    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\n');
%     fclose(fid);
% end
% 
% function write_pvd(pvd_filename, pvd_data)
%     fid_pvd = fopen(pvd_filename, 'w');
%     fprintf(fid_pvd, '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n');
%     fprintf(fid_pvd, '  <Collection>\n');
%     for i = 1:length(pvd_data)
%         fprintf(fid_pvd, '    <DataSet timestep="%.4f" group="" part="0" file="%s"/>\n', pvd_data{i}.time, pvd_data{i}.file);
%     end
%     fprintf(fid_pvd, '  </Collection>\n</VTKFile>\n');
%     fclose(fid_pvd);
% end
% 
% %% ====== PCD BUILDER (2D ADAPTED BDF2) ======
% function [Mfun, data] = make_pcd_2d_supg_gmg(K, Kp, Mp, Rup, Ux, Uy, mesh, fem, mu, p_pin, rho, CI, dt, is_bdf2)
%   Xc=mesh.Xc; Yc=mesh.Yc; Nx=mesh.Nx; Ny=mesh.Ny;
%   Nn=mesh.Nn; Np=mesh.Np; 
%   offUx=0; offUy=Nn; offP=2*Nn;
%   Ph1=fem.Ph1; DPh1=fem.DPh1; gw=fem.gw;
% 
%   if is_bdf2, time_fac_tau = 3.0; alpha_t = 1.5; else, time_fac_tau = 2.0; alpha_t = 1.0; end
% 
%   iu = [offUx+(1:Nn), offUy+(1:Nn)];
%   ip = offP+(1:Np);
% 
%   Fhat = K(iu,iu); 
%   B    = K(ip,iu);
% 
%   % Build VECTOR GMG hierarchy (2D) - Pass is_bdf2
%   data.gmg_Vel = setup_gmg_vector_levels(Fhat, Nx, Ny, Xc, Yc, Nn, Ux, Uy, dt, is_bdf2);
% 
%   % Pressure Preconditioner Setup (PCD)
%   dMp_proj = decomposition(Mp, 'chol');
%   apx = dMp_proj \ (Rup*Ux(:)); apy = dMp_proj \ (Rup*Uy(:));
% 
%   Ap = spalloc(Np,Np, Np*9);
%   M1 = fem.M1; K1 = fem.K1;
% 
%   for ey=1:Ny, hy=Yc(ey+1)-Yc(ey); Jy=[ey,ey+1];
%   for ex=1:Nx, hx=Xc(ex+1)-Xc(ex); Jx=[ex,ex+1];
%       [IIp,JJp]=ndgrid(Jx,Jy); NlocP=IIp(:)+(JJp(:)-1)*(Nx+1);
%       u_elem=apx(NlocP); v_elem=apy(NlocP);
% 
%       Kpx=kron(M1,K1)*(hy/hx); Kpy=kron(K1,M1)*(hx/hy);
%       Kp_e=Kpx+Kpy;
% 
%       h_iso=sqrt(hx*hy); u_mag=sqrt(mean(u_elem.^2+v_elem.^2))+1e-12;
% 
%       % Update tau calculation in preconditioner for BDF2
%       inv2=(time_fac_tau/dt)^2 + (rho*(2*u_mag/h_iso))^2+(CI^2)*(mu^2)*((2/hx)^4+(2/hy)^4); 
%       tau_supg=1.0/sqrt(inv2+eps);
% 
%       Ape=zeros(4,4);
%       for gy=1:numel(gw), py=Ph1(:,gy); dpy=DPh1(:,gy);
%       for gx=1:numel(gw), px=Ph1(:,gx); dpx=DPh1(:,gx);
%           idx=1; val_u=0; val_v=0;
%           for j=1:2,for i=1:2, b=px(i)*py(j); val_u=val_u+u_elem(idx)*b; val_v=val_v+v_elem(idx)*b; idx=idx+1; end,end
%           wJ=gw(gx)*gw(gy)*hx*hy;
% 
%           Px=px*px.'; Py=py*py.'; Dkx=px*dpx.'; Dky=py*dpy.';
% 
%           MatAdv=(val_u/hx)*kron(Py,Dkx)+(val_v/hy)*kron(Dky,Px);
% 
%           dNx=kron(py,dpx); dNy=kron(dpy,px);
%           ST=(val_u/hx)*dNx+(val_v/hy)*dNy;
% 
%           N_vec = kron(py, px);
% 
%           % Note: Reaction term in PCD scaled by alpha_t for BDF2
%           Ape = Ape + wJ * ( MatAdv + tau_supg * (ST * ST.') + tau_supg * (rho * alpha_t/dt) * (ST * N_vec.') );
%       end,end
%       Ap(NlocP,NlocP)=Ap(NlocP,NlocP)+(mu*Kp_e+Ape);
%   end,end
% 
%   % Inverse mass term scaled by alpha_t for BDF2
%   Ap = Ap + (alpha_t/dt) * Mp;
% 
%   Ap(p_pin,:) = 0; Ap(:,p_pin) = 0; Ap(p_pin,p_pin) = 1;
%   data.gmg_Ap = setup_gmg_levels(Ap, Nx, Ny, Xc, Yc, 'general', p_pin);
%   data.gmg_Mp = setup_gmg_levels(Mp, Nx, Ny, Xc, Yc, 'mass', p_pin);
%   data.gmg_Shat = setup_gmg_levels(Kp, Nx, Ny, Xc, Yc, 'laplacian', p_pin);
%   data.iu = iu; data.ip = ip; data.B = B; data.Ap = Ap;
% 
%   Mfun = @(v) apply_pcd_gmg(v, data);
% end
% 
% %% GMG HELPERS 2D
% function mg_struct = setup_gmg_vector_levels(F_coupled, Nx, Ny, Xc, Yc, Nn, Ux, Uy, dt, is_bdf2)
%     levels = {};
%     A_scalar = F_coupled(1:Nn, 1:Nn); 
%     lvl.type = 'fine_scalar'; lvl.A_scalar = A_scalar;
%     try opts.tol=1e-2; opts.maxit=15; opts.disp=0; lvl.lambda_max = abs(eigs(A_scalar, 1, 'lm', opts))*1.1; catch; lvl.lambda_max = norm(A_scalar, 1); end
%     lvl.Nx = Nx; lvl.Ny = Ny; lvl.Nn = Nn;
%     levels{1} = lvl;
%     current_Nx = Nx; current_Ny = Ny; current_Xc = Xc; current_Yc = Yc;
%     cur_Ux = Ux; cur_Uy = Uy;
%     level_idx = 1;
%     while current_Nx > 2
%         level_idx = level_idx + 1;
%         next_Nx = current_Nx / 2; next_Ny = current_Ny / 2;
%         next_Xc = current_Xc(1:2:end); next_Yc = current_Yc(1:2:end);
%         [next_Ux, next_Uy] = restrict_velocity_Q2_components(cur_Ux, cur_Uy, current_Nx, current_Ny);
%         P_scalar = build_prolongation_Q2_2d(next_Nx, next_Ny);
%         lvl_c.P_scalar = P_scalar; lvl_c.R_scalar = P_scalar'; lvl_c.Nn = size(P_scalar, 2); 
%         if next_Nx == 2
%             lvl_c.type = 'coarse_coupled';
%             lvl_c.A_coupled = assemble_coupled_coarse(next_Nx, next_Ny, next_Xc, next_Yc, next_Ux, next_Uy, dt, is_bdf2);
%             lvl_c.LU = decomposition(lvl_c.A_coupled, 'lu');
%         else
%             lvl_c.type = 'fine_scalar';
%             lvl_c.A_scalar = assemble_velocity_scalar_coarse(next_Nx, next_Ny, next_Xc, next_Yc, dt, is_bdf2);
%             try lvl_c.lambda_max = abs(eigs(lvl_c.A_scalar, 1, 'lm', opts))*1.1; catch; lvl_c.lambda_max = norm(lvl_c.A_scalar, 1); end
%         end
%         levels{level_idx} = lvl_c;
%         current_Nx = next_Nx; current_Ny = next_Ny; current_Xc = next_Xc; current_Yc = next_Yc;
%         cur_Ux = next_Ux; cur_Uy = next_Uy;
%     end
%     mg_struct.levels = levels; mg_struct.num_levels = level_idx;
% end
% 
% function [rc_u, rc_v] = restrict_velocity_Q2_components(r_u, r_v, Nf_x, Nf_y)
%     rc_u = restrict_velocity_Q2(r_u, Nf_x, Nf_y); rc_v = restrict_velocity_Q2(r_v, Nf_x, Nf_y);
% end
% function Uc = restrict_velocity_Q2(Uf, Nf_x, Nf_y)
%     Uf_2d = reshape(Uf, 2*Nf_x+1, 2*Nf_y+1); Uc_2d = Uf_2d(1:2:end, 1:2:end); Uc = Uc_2d(:);
% end
% 
% % === GMG Coarse Grid Updated for BDF2 ===
% function K = assemble_coupled_coarse(Nx, Ny, Xc, Yc, Ux, Uy, dt, is_bdf2)
%     nx = 2*Nx + 1;  ny = 2*Ny + 1; Nn = nx*ny; ndof_v = 2*Nn;
%     Re_book = 400; L_domain = 1; mu = L_domain / Re_book; rho = 1.0; gamma_gd = 0; CI = 4;
% 
%     if is_bdf2, time_fac = 3.0; alpha_t = 1.5; else, time_fac = 2.0; alpha_t = 1.0; end
% 
%     K = spalloc(ndof_v, ndof_v, ndof_v * 50);
%     phi2  = @(xi) [ 2*xi.^2 - 3*xi + 1 ; 4*xi - 4*xi.^2 ; 2*xi.^2 - xi ]; dphi2 = @(xi) [ 4*xi - 3 ; 4 - 8*xi ; 4*xi - 1 ];
%     gp = 0.5*([-sqrt(3/5), 0, sqrt(3/5)]+1); gw = 0.5*[5/9, 8/9, 5/9]; ng = 3;
%     M2=zeros(3); K2=zeros(3); G2=zeros(3); GT2=zeros(3);
%     for g=1:3, M2 = M2 + (phi2(gp(g))*phi2(gp(g))')*gw(g); K2 = K2 + (dphi2(gp(g))*dphi2(gp(g))')*gw(g);
%         G2 = G2 + (phi2(gp(g))*dphi2(gp(g))')*gw(g); GT2 = GT2 + (dphi2(gp(g))*phi2(gp(g))')*gw(g); end
%     Ph  = zeros(3, ng); DPh = zeros(3, ng); for g=1:ng, Ph(:,g)=phi2(gp(g)); DPh(:,g)=dphi2(gp(g)); end
%     for ey = 1:Ny, hy = Yc(ey+1) - Yc(ey); 
%     for ex = 1:Nx, hx = Xc(ex+1) - Xc(ex); 
%         ix = [2*ex-1, 2*ex, 2*ex+1]; iy = [2*ey-1, 2*ey, 2*ey+1];
%         [II,JJ] = ndgrid(ix,iy); Nloc = II(:) + (JJ(:)-1)*nx;
%         dUx = Nloc; dUy = Nn + Nloc;
%         u_loc = Ux(Nloc); v_loc = Uy(Nloc);
%         Kxx = kron(M2, K2) * (hy/hx); Kyy = kron(K2, M2) * (hx/hy);
%         Kvisc = mu * (Kxx + Kyy);
%         Mxx = (rho*alpha_t/dt) * (hx*hy) * kron(M2, M2); % Scaled Mass
%         Kgd_xx = gamma_gd * (hy/hx) * kron(M2, K2); Kgd_yy = gamma_gd * (hx/hy) * kron(K2, M2);
%         Kgd_xy = gamma_gd * kron(GT2, G2); Kgd_yx = gamma_gd * kron(G2, GT2);
%         Ke_adv = zeros(9,9); Ke_supg = zeros(9,9);
%         h_iso = sqrt(hx*hy); u_mag = sqrt(mean(u_loc(:).^2 + v_loc(:).^2)) + 1e-12;
%         inv2  = (time_fac/dt)^2 + (rho*(2*u_mag/h_iso))^2 + (CI^2)*(mu^2)*((2/hx)^4 + (2/hy)^4); tau   = 1.0/sqrt(inv2 + eps);
%         for gy = 1:ng, py = Ph(:,gy); dpy = DPh(:,gy);
%         for gx = 1:ng, px = Ph(:,gx); dpx = DPh(:,gx);
%             val_u = 0; val_v = 0; idx_q = 1;
%             for j=1:3,for i=1:3, bval = px(i)*py(j); val_u = val_u + u_loc(idx_q)*bval; val_v = val_v + v_loc(idx_q)*bval; idx_q = idx_q + 1; end,end
%             wJ = gw(gx)*gw(gy) * hx*hy;
%             dNx = kron(py, dpx) / hx; dNy = kron(dpy, px) / hy;
%             N   = kron(py, px);
%             L_vel = val_u * dNx + val_v * dNy;
%             Ke_adv = Ke_adv + wJ * rho * (L_vel * N.');
%             Ke_supg = Ke_supg + wJ * tau * (L_vel * L_vel.') + wJ * (rho*alpha_t/dt) * ((tau * L_vel) * N.');
%         end,end
%         K(dUx,dUx) = K(dUx,dUx) + Mxx + Kvisc + Kgd_xx + Ke_adv + Ke_supg;
%         K(dUy,dUy) = K(dUy,dUy) + Mxx + Kvisc + Kgd_yy + Ke_adv + Ke_supg;
%         K(dUx,dUy) = K(dUx,dUy) + Kgd_xy; K(dUy,dUx) = K(dUy,dUx) + Kgd_yx;
%     end,end
%     [Ix, Iy] = ndgrid(1:nx, 1:ny); nodes = (Ix(:)) + (Iy(:)-1)*nx;
%     is_bdry = (Ix==1 | Ix==nx | Iy==1 | Iy==ny); bdry_nodes = nodes(is_bdry);
%     all_bdry = [bdry_nodes; Nn + bdry_nodes];
%     K(all_bdry, :) = 0; K = K + sparse(all_bdry, all_bdry, 1, ndof_v, ndof_v);
% end
% 
% function K = assemble_velocity_scalar_coarse(Nx, Ny, Xc, Yc, dt, is_bdf2)
%     nx = 2*Nx+1; ny = 2*Ny+1; Nn = nx*ny; K = spalloc(Nn, Nn, Nn*9);
% 
%     if is_bdf2, alpha_t = 1.5; else, alpha_t = 1.0; end
% 
%     phi2  = @(xi) [ 2*xi.^2 - 3*xi + 1 ; 4*xi - 4*xi.^2 ; 2*xi.^2 - xi ]; dphi2 = @(xi) [ 4*xi - 3 ; 4 - 8*xi ; 4*xi - 1 ];
%     gp = 0.5*([-sqrt(3/5), 0, sqrt(3/5)]+1); gw = 0.5*[5/9, 8/9, 5/9];
%     M2=zeros(3); K2=zeros(3); for g=1:3, M2=M2+(phi2(gp(g))*phi2(gp(g))')*gw(g); K2=K2+(dphi2(gp(g))*dphi2(gp(g))')*gw(g); end
%     for ey=1:Ny, hy=Yc(ey+1)-Yc(ey); 
%     for ex=1:Nx, hx=Xc(ex+1)-Xc(ex); 
%         ix = [2*ex-1, 2*ex, 2*ex+1]; iy = [2*ey-1, 2*ey, 2*ey+1];
%         [II,JJ] = ndgrid(ix,iy); idx = II(:) + (JJ(:)-1)*nx;
%         Kxx = kron(M2, K2) * (hy/hx); Kyy = kron(K2, M2) * (hx/hy);
%         M_loc = (alpha_t/dt) * (hx*hy) * kron(M2, M2); % Scaled by BDF coeff
%         Ke = M_loc + (Kxx + Kyy); 
%         K(idx,idx) = K(idx,idx) + Ke;
%     end,end
%     [Ix, Iy] = ndgrid(1:nx, 1:ny); nodes = (Ix(:)) + (Iy(:)-1)*nx;
%     is_bdry = (Ix==1 | Ix==nx | Iy==1 | Iy==ny); bdry_nodes = nodes(is_bdry);
%     K(bdry_nodes, :) = 0; K = K + sparse(bdry_nodes, bdry_nodes, 1, Nn, Nn);
% end
% 
% function mg_struct = setup_gmg_levels(A_fine, Nx, Ny, Xc, Yc, type, p_pin)
%     levels = {};
%     lvl.A = A_fine; lvl.Nx = Nx; lvl.Ny = Ny; lvl.p_pin = p_pin;
%     try opts.tol=1e-2; opts.maxit=15; opts.disp=0; lvl.lambda_max = abs(eigs(A_fine, 1, 'lm', opts))*1.1; catch; lvl.lambda_max = norm(A_fine, 1); end
%     levels{1} = lvl;
%     current_Nx = Nx; current_Ny = Ny; current_Xc = Xc; current_Yc = Yc;
%     level_idx = 1;
%     while current_Nx > 2
%         level_idx = level_idx + 1;
%         next_Nx = current_Nx / 2; next_Ny = current_Ny / 2;
%         next_Xc = current_Xc(1:2:end); next_Yc = current_Yc(1:2:end);
%         if strcmp(type, 'mass')
%             A_coarse = assemble_pressure_matrix(next_Nx, next_Ny, next_Xc, next_Yc, 'mass');
%         else
%             A_coarse = assemble_pressure_matrix(next_Nx, next_Ny, next_Xc, next_Yc, 'laplacian');
%         end
%         p_pin_coarse = [];
%         if ~isempty(p_pin)
%              p_pin_coarse = sub2ind([next_Nx+1, next_Ny+1], round(next_Nx/2)+1, round(next_Ny/2)+1);
%             A_coarse(p_pin_coarse,:) = 0; A_coarse(:,p_pin_coarse) = 0; A_coarse(p_pin_coarse,p_pin_coarse) = 1;
%         end
%         lvl_c.A = A_coarse; lvl_c.p_pin = p_pin_coarse;
%         lvl_c.P = build_prolongation_2d(next_Nx, next_Ny); lvl_c.R = lvl_c.P';
%         try lvl_c.lambda_max = abs(eigs(A_coarse, 1, 'lm', opts))*1.1; catch; lvl_c.lambda_max = norm(A_coarse, 1); end
%         if next_Nx == 2 || next_Nx == 1, lvl_c.LU = decomposition(A_coarse, 'lu'); end
%         levels{level_idx} = lvl_c;
%         current_Nx = next_Nx; current_Ny = next_Ny; current_Xc = next_Xc; current_Yc = next_Yc;
%     end
%     mg_struct.levels = levels; mg_struct.num_levels = level_idx;
% end
% 
% function x = v_cycle(mg, lvl, b, x)
%     b = reshape(b, [], 1); x = reshape(x, [], 1);
%     L = mg.levels{lvl};
%     if lvl == mg.num_levels, x = L.LU \ b; x = reshape(x, [], 1); return; end
%     x = smooth_chebyshev(L.A, b, x, 2, L.lambda_max);
%     r = b - L.A * x;
%     if ~isempty(L.p_pin), r(L.p_pin) = 0; end
%     rc = mg.levels{lvl+1}.R * r;
%     xc = zeros(size(rc)); xc = v_cycle(mg, lvl+1, rc, xc);
%     x = x + mg.levels{lvl+1}.P * xc;
%     x = smooth_chebyshev(L.A, b, x, 2, L.lambda_max);
% end
% 
% function y = apply_pcd_gmg(v, D)
%   vu = v(D.iu); vu = reshape(vu, [], 1); vp = v(D.ip); vp = reshape(vp, [], 1);
%   yu = v_cycle_vector(D.gmg_Vel, 1, vu, zeros(size(vu)));
%   rhs_p = vp - D.B * yu;
%   t1 = v_cycle(D.gmg_Shat, 1, rhs_p, zeros(size(rhs_p)));
%   t2 = D.Ap * t1;
%   yp = v_cycle(D.gmg_Mp, 1, t2, zeros(size(t2)));
%   y = zeros(size(v)); y(D.iu) = yu; y(D.ip) = -yp;
% end
% 
% function K = assemble_pressure_matrix(Nx, Ny, Xc, Yc, type)
%     Np = (Nx+1)*(Ny+1); K = spalloc(Np, Np, Np*9);
%     phi1=@(x)[1-x;x]; dphi1=@(x)[-1;1]; gp=0.5*([-sqrt(3/5),0,sqrt(3/5)]+1); gw=0.5*[5/9,8/9,5/9];
%     M1=zeros(2); K1=zeros(2);
%     for g=1:3, M1=M1+(phi1(gp(g))*phi1(gp(g))')*gw(g); K1=K1+(dphi1(gp(g))*dphi1(gp(g))')*gw(g); end
%     for ey=1:Ny, hy=Yc(ey+1)-Yc(ey); Jy=[ey,ey+1];
%     for ex=1:Nx, hx=Xc(ex+1)-Xc(ex); Jx=[ex,ex+1];
%         [II,JJ]=ndgrid(Jx,Jy); idx = II(:)+(JJ(:)-1)*(Nx+1);
%         if strcmp(type, 'mass'), Ke = (hx*hy) * kron(M1, M1);
%         else, Kx = kron(M1, K1)*(hy/hx); Ky = kron(K1, M1)*(hx/hy); Ke = Kx+Ky; end
%         K(idx,idx) = K(idx,idx) + Ke;
%     end,end
% end
% 
% function P = build_prolongation_Q2_2d(Nc_x, Nc_y)
%     Px = build_prolongation_Q2_1d(Nc_x); Py = build_prolongation_Q2_1d(Nc_y); P = kron(Py, Px);
% end
% function P1 = build_prolongation_Q2_1d(Nc)
%     N_coarse = 2*Nc + 1; N_fine = 4*Nc + 1; P1 = spalloc(N_fine, N_coarse, 3*N_fine);
%     for e = 1:Nc
%         cL = 2*(e-1) + 1; cM = cL+1; cR = cL+2;
%         f1 = 4*(e-1) + 1; f2 = f1+1; f3 = f1+2; f4 = f1+3; f5 = f1+4;
%         P1(f1, cL) = 1.0; P1(f2, cL) = 0.375; P1(f2, cM) = 0.75; P1(f2, cR) = -0.125;
%         P1(f3, cM) = 1.0; P1(f4, cL) = -0.125; P1(f4, cM) = 0.75; P1(f4, cR) = 0.375; P1(f5, cR) = 1.0;
%     end
% end
% function P = build_prolongation_2d(Nc_x, Nc_y)
%     Px = build_prolongation_1d(Nc_x); Py = build_prolongation_1d(Nc_y); P = kron(Py, Px);
% end
% function P1 = build_prolongation_1d(Nc)
%     Nf = 2*Nc; P1 = spalloc(Nf+1, Nc+1, 3*(Nf+1));
%     for i = 1:Nc, c_idx = i; f_idx_L = 2*i-1; f_idx_M = 2*i; P1(f_idx_L, c_idx) = 1.0; P1(f_idx_M, c_idx) = 0.5; end
%     for i=1:Nc, P1(2*i, i+1) = 0.5; P1(2*i+1, i+1) = 1.0; end
% end
% function x = v_cycle_vector(mg, lvl, b, x)
%     L = mg.levels{lvl};
%     if strcmp(L.type, 'coarse_coupled'), x = L.LU \ b; return; end
%     Nn = L.Nn; bx = b(1:Nn); by = b(Nn+1:2*Nn); xx = x(1:Nn); xy = x(Nn+1:2*Nn);
%     xx = smooth_chebyshev(L.A_scalar, bx, xx, 2, L.lambda_max); xy = smooth_chebyshev(L.A_scalar, by, xy, 2, L.lambda_max);
%     rx = bx - L.A_scalar * xx; ry = by - L.A_scalar * xy;
%     rxc = mg.levels{lvl+1}.R_scalar * rx; ryc = mg.levels{lvl+1}.R_scalar * ry;
%     bc = [rxc; ryc]; xc = zeros(size(bc)); xc = v_cycle_vector(mg, lvl+1, bc, xc);
%     Nnc = mg.levels{lvl+1}.Nn; cxc = xc(1:Nnc); cyc = xc(Nnc+1:2*Nnc);
%     xx = xx + mg.levels{lvl+1}.P_scalar * cxc; xy = xy + mg.levels{lvl+1}.P_scalar * cyc;
%     xx = smooth_chebyshev(L.A_scalar, bx, xx, 2, L.lambda_max); xy = smooth_chebyshev(L.A_scalar, by, xy, 2, L.lambda_max);
%     x = [xx; xy];
% end
% function x = smooth_chebyshev(A, b, x, steps, lambda_max)
%     r = b - A*x; D_inv = 1./diag(A); D_inv(isinf(D_inv)) = 0; omega = 2/3; 
%     for k = 1:steps, x = x + omega * (D_inv .* r); if k < steps, r = b - A*x; end, end
% end