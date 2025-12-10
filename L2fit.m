function driver_ns_2d_bdf2_supg_final()
% Final Robust Driver: 
% 1. Handles 'Time Lag' in restarts automatically.
% 2. Generates 'reconstructed_wiggles.pvd' automatically at the end.

clear; clc;

%% ---------------- User Parameters ----------------
Re_book = 8100;          
L_domain = 1;           
mu = L_domain / Re_book; 
rho = 1.0;

% Output Config
pvd_filename = sprintf('ns_2d_opt_bdf2_Re%d.pvd', Re_book);
output_stride = 1; 

% Grid & Solver
Nx = 64; Ny = 64;                 
CI = 4; gamma_gd = 0*mu; 
maxPicard = 50; restart = 1000; maxit = 1000; 
tolPicardAbs = 1e-8; tolPicardRel = 1e-6; tol_gmres_base = 1e-3;

% --- Restart & Time Control ---
use_restart = false;              
checkpoint_file = 'checkpoint_ns_2d.mat';

% SET YOUR TARGETS HERE
dt = 0.1;               
T_final = 1;   % Code will run untill this PHYSICAL TIME is reached

% --- Bifurcation Analysis ---
analyze_bifurcation = true;
target_freq = 0.41;                
omega_bif = 2 * pi * target_freq;
start_analysis_time = 0;         

fprintf('--- 2D NS Final Driver (Re=%d) ---\n', Re_book);

%% ---------------- 1. Setup ----------------
[mesh, fem] = setup_grid_and_fem(Nx, Ny, L_domain);
[vel_mask, valUx, valUy, vel_dofs, p_pin] = setup_bcs(mesh);
% Pre-assembly
[K_static, M_global, Mp, Kp, Rup] = assemble_static_linear_parts(mesh, fem, mu, gamma_gd);
M_bdf_global = blkdiag(M_global, M_global, sparse(mesh.Np,mesh.Np));

%% ---------------- 2. Initialization & Restart ----------------
% Initialize Accumulators
sum_u = zeros(mesh.nx, mesh.ny); sum_v = zeros(mesh.nx, mesh.ny);
sum_u_c = zeros(mesh.nx, mesh.ny); sum_v_c = zeros(mesh.nx, mesh.ny);
sum_u_s = zeros(mesh.nx, mesh.ny); sum_v_s = zeros(mesh.nx, mesh.ny);
T_sum = 0; C_sum = 0; S_sum = 0; CS_sum = 0;

if use_restart && isfile(checkpoint_file)
    fprintf('>> Loading restart file...\n');
    load(checkpoint_file, 'Ux', 'Uy', 'Pp', 'Ux_n', 'Uy_n', 'Ux_nm1', 'Uy_nm1', ...
                          'time', 'last_ts', 'frame_count', 'pvd_data');
    
    % Try loading statistics
    chk_data = load(checkpoint_file);
    if isfield(chk_data, 'sum_u')
        sum_u = chk_data.sum_u; sum_v = chk_data.sum_v;
        sum_u_c = chk_data.sum_u_c; sum_v_c = chk_data.sum_v_c;
        sum_u_s = chk_data.sum_u_s; sum_v_s = chk_data.sum_v_s;
        T_sum = chk_data.T_sum; C_sum = chk_data.C_sum; 
        S_sum = chk_data.S_sum; CS_sum = chk_data.CS_sum;
    else
        fprintf('   Warning: No previous bifurcation stats found. Starting fresh.\n');
    end
    start_step = last_ts + 1;
else
    fprintf('>> Starting from scratch.\n');
    Ux = zeros(mesh.nx, mesh.ny); Uy = zeros(mesh.nx, mesh.ny); Pp = zeros(Nx+1, Ny+1);
    Ux(vel_mask) = valUx(vel_mask); Uy(vel_mask) = valUy(vel_mask);
    Ux_n = Ux; Uy_n = Uy; Ux_nm1 = Ux; Uy_nm1 = Uy;
    time = 0; frame_count = 0; start_step = 1; pvd_data = {};
end

%% ---------------- 3. Correct Loop Range ----------------
if time < T_final
    remaining_time = T_final - time;
    steps_needed = ceil(remaining_time / dt);
    end_step = start_step + steps_needed;
    fprintf('>> Auto-Correction: Running %d steps to reach t=%.1f\n', steps_needed, T_final);
else
    fprintf('>> Time reached. Adding 10 extra steps for safety.\n');
    end_step = start_step + 10;
end

%% ---------------- 4. Time Loop ----------------
for ts = start_step:end_step
    time = time + dt;
    
    % BDF Setup
    if ts == 1
        is_bdf2 = false; alpha_t = 1.0; beta_n = 1.0; beta_nm1 = 0.0;
        if ts==start_step, fprintf('   [Restart Step - BDF1 Fallback may apply]\n'); end
    else
        is_bdf2 = true; alpha_t = 1.5; beta_n = 2.0; beta_nm1 = -0.5;
    end
    
    % Linear System Construction
    K_linear_step = K_static + (alpha_t * rho / dt) * M_bdf_global;
    u_n_vec = [Ux_n(:); Uy_n(:)]; u_nm1_vec = [Ux_nm1(:); Uy_nm1(:)];
    hist_vec = beta_n * u_n_vec + beta_nm1 * u_nm1_vec;
    b_history_lin = (rho / dt) * (M_bdf_global * [hist_vec; zeros(mesh.Np,1)]); 
    
    % Nonlinear Solve
    fprintf('Step %d/%d (t=%.3f)', ts, end_step, time);
    res_0 = 1.0; 
    for it = 1:maxPicard
        u_curr_vec = [Ux(:); Uy(:); Pp(:)];
        [K_nl, b_supg] = assemble_nonlinear_supg(mesh, fem, Ux, Uy, Ux_n, Uy_n, Ux_nm1, Uy_nm1, ...
                                                 rho, mu, dt, CI, gamma_gd, is_bdf2);
        K = K_linear_step + K_nl; b = b_history_lin + b_supg;
        [K, b] = apply_boundary_conditions(K, b, vel_dofs, valUx, valUy, p_pin, mesh, fem);
        
        res_norm = norm(K * u_curr_vec - b);
        if it==1, res_0 = res_norm; end
        
        if res_norm < tolPicardAbs || (res_norm/(res_0+1e-20)) < tolPicardRel
            fprintf(' -> Conv (it %d)\n', it); break; 
        end
        
        [Mfun, ~] = make_pcd_2d_supg_gmg(K, Kp, Mp, Rup, Ux, Uy, mesh, fem, mu, p_pin, rho, CI, dt, is_bdf2);
        [U_gmres, ~] = gmres(K, b, restart, max(1e-12, tol_gmres_base*res_norm), maxit, Mfun, [], u_curr_vec);
        
        Ux = reshape(U_gmres(fem.dof_u), mesh.nx, mesh.ny);
        Uy = reshape(U_gmres(fem.dof_v), mesh.nx, mesh.ny);
        Pp = reshape(U_gmres(fem.dof_p), Nx+1, Ny+1);
    end
    
    % History Update
    Ux_nm1 = Ux_n; Uy_nm1 = Uy_n; Ux_n = Ux; Uy_n = Uy;
    
    % Stats Accumulation
    if analyze_bifurcation && time > start_analysis_time
        c = cos(omega_bif * time); s = sin(omega_bif * time);
        sum_u = sum_u + Ux*dt; sum_v = sum_v + Uy*dt;
        sum_u_c = sum_u_c + Ux*c*dt; sum_v_c = sum_v_c + Uy*c*dt;
        sum_u_s = sum_u_s + Ux*s*dt; sum_v_s = sum_v_s + Uy*s*dt;
        T_sum = T_sum + dt; C_sum = C_sum + c^2*dt; S_sum = S_sum + s^2*dt; CS_sum = CS_sum + c*s*dt;
    end
    
    % Output
    if mod(ts, output_stride) == 0 || ts == end_step
        frame_count = frame_count + 1;
        save_vtu_output_2d(Ux, Uy, Pp, mesh, Re_book, frame_count);
        pvd_data{end+1} = struct('time', time, 'file', sprintf('nst_2d_opt_bdf2_Re%d_%04d.vtu', Re_book, frame_count));
        
        last_ts = ts;
        save(checkpoint_file, 'Ux', 'Uy', 'Pp', 'Ux_n', 'Uy_n', 'Ux_nm1', 'Uy_nm1', ...
                              'time', 'last_ts', 'frame_count', 'pvd_data', ...
                              'sum_u', 'sum_v', 'sum_u_c', 'sum_v_c', 'sum_u_s', 'sum_v_s', ...
                              'T_sum', 'C_sum', 'S_sum', 'CS_sum');
    end
end
write_pvd(pvd_filename, pvd_data);

% %% ---------------- 5. POST-PROCESSING (Animation) ----------------
% if analyze_bifurcation && T_sum > 0
%     fprintf('\n--- Generating Traveling Wave Animation ---\n');
%     Ux_mean = sum_u / T_sum; Uy_mean = sum_v / T_sum;
%     Det = C_sum * S_sum - CS_sum^2;
% 
%     if abs(Det) > 1e-12
%         Ux_real = (S_sum * sum_u_c - CS_sum * sum_u_s) / Det;
%         Ux_imag = (C_sum * sum_u_s - CS_sum * sum_u_c) / Det;
%         Uy_real = (S_sum * sum_v_c - CS_sum * sum_v_s) / Det;
%         Uy_imag = (C_sum * sum_v_s - CS_sum * sum_v_c) / Det;
% 
%         % Generate Movie Frames (20 frames for one cycle)
%         anim_data = {};
%         n_frames = 20;
%         base_id = 900000;
% 
%         for k = 1:n_frames
%             theta = 2*pi*(k-1)/n_frames;
%             % Reconstruct: Real*cos + Imag*sin
%             U_rec = Ux_real*cos(theta) + Ux_imag*sin(theta);
%             V_rec = Uy_real*cos(theta) + Uy_imag*sin(theta);
% 
%             fid = base_id + k;
%             save_vtu_output_2d(U_rec, V_rec, Pp*0, mesh, Re_book, fid);
% 
%             fname = sprintf('nst_2d_opt_bdf2_Re%d_%04d.vtu', Re_book, fid);
%             anim_data{end+1} = struct('time', (k-1)/n_frames, 'file', fname);
%         end
%         write_pvd('reconstructed_wiggles.pvd', anim_data);
%         fprintf('>> DONE. Open "reconstructed_wiggles.pvd" in ParaView!\n');
%     else
%         fprintf('Warning: Determinant too small to solve system.\n');
%     end
% else
%     fprintf('Warning: T_sum is 0. No data collected.\n');
% end
%% ---------------- 5. POST-PROCESSING (Animation) ----------------
if analyze_bifurcation && T_sum > 0
    fprintf('\n--- Generating Traveling Wave Animation ---\n');
    Ux_mean = sum_u / T_sum; Uy_mean = sum_v / T_sum;
    Det = C_sum * S_sum - CS_sum^2;
    
    if abs(Det) > 1e-12
        Ux_real = (S_sum * sum_u_c - CS_sum * sum_u_s) / Det;
        Ux_imag = (C_sum * sum_u_s - CS_sum * sum_u_c) / Det;
        Uy_real = (S_sum * sum_v_c - CS_sum * sum_v_s) / Det;
        Uy_imag = (C_sum * sum_v_s - CS_sum * sum_v_c) / Det;
        
        % --- ANIMATION CONFIGURATION ---
        num_cycles = 10;          % <--- Change this to run more cycles (e.g., 3, 5, 10)
        frames_per_cycle = 20;   % <--- Keep resolution high (20 or 30 per cycle)
        n_frames = num_cycles * frames_per_cycle; 
        
        anim_data = {};
        base_id = 900000;
        
        fprintf('>> Generatng %d frames over %d cycles...\n', n_frames, num_cycles);
        
        for k = 1:n_frames
            % Calculate phase angle: Map k from 0 to (num_cycles * 2*pi)
            theta = (2 * pi * num_cycles) * (k-1) / n_frames;
            
            % Reconstruct: Real*cos + Imag*sin
            U_rec = Ux_real*cos(theta) + Ux_imag*sin(theta);
            V_rec = Uy_real*cos(theta) + Uy_imag*sin(theta);
            
            fid = base_id + k;
            % Note: Passing fid ensures unique filenames for all frames
            save_vtu_output_2d(U_rec, V_rec, Pp*0, mesh, Re_book, fid);
            
            fname = sprintf('nst_2d_opt_bdf2_Re%d_%04d.vtu', Re_book, fid);
            
            % Save time as "cycle progress" (e.g., 0.5 = half a cycle, 2.0 = end of 2nd cycle)
            anim_data{end+1} = struct('time', (k-1)/frames_per_cycle, 'file', fname);
        end
        write_pvd('reconstructed_wiggles.pvd', anim_data);
        fprintf('>> DONE. Open "reconstructed_wiggles.pvd" in ParaView!\n');
    else
        fprintf('Warning: Determinant too small to solve system.\n');
    end
else
    fprintf('Warning: T_sum is 0. No data collected.\n');
end
end

% function write_pvd(fname, data)
%     fid = fopen(fname, 'w');
%     fprintf(fid, '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n');
%     for i=1:length(data)
%         fprintf(fid, '<DataSet timestep="%.5f" file="%s"/>\n', data{i}.time, data{i}.file);
%     end
%     fprintf(fid, '</Collection>\n</VTKFile>\n'); fclose(fid);
% end

% --- Helper to write a simple PVD for a single file ---
function write_single_frame_pvd(pvd_name, vtu_file)
    fid = fopen(pvd_name, 'w');
    fprintf(fid, '<?xml version="1.0"?>\n');
    fprintf(fid, '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n');
    fprintf(fid, '  <Collection>\n');
    fprintf(fid, '    <DataSet timestep="0.0" group="" part="0" file="%s"/>\n', vtu_file);
    fprintf(fid, '  </Collection>\n');
    fprintf(fid, '</VTKFile>\n');
    fclose(fid);
end

% --- Helper for Saving Special Fields (Mean/Mode) ---
function save_vtu_special(filename, U, V, P, mesh)
    % Reuse your existing logic but with custom filename
    % We assume P is zero for modes if not needed
    % Flatten
    u_flat = U(:); v_flat = V(:); p_flat = P(:);
    
    % Interpolate P to nodes if needed, or just save zeros
    % Assuming Q2-Q1, we just write data. 
    % (You can copy the internals of save_vtu_output_2d here but simplify)
    
    % Open file
    fid = fopen(filename, 'w');
    fprintf(fid, '<?xml version="1.0"?>\n');
    fprintf(fid, '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n');
    fprintf(fid, '  <UnstructuredGrid>\n');
    fprintf(fid, '    <Piece NumberOfPoints="%d" NumberOfCells="%d">\n', mesh.n_nodes, mesh.n_elem);
    
    % Points
    fprintf(fid, '      <Points>\n');
    fprintf(fid, '        <DataArray type="Float32" NumberOfComponents="3" format="ascii">\n');
    % Assuming mesh.X and mesh.Y are available
    for i = 1:mesh.n_nodes
        fprintf(fid, '%.5f %.5f 0.0 ', mesh.X(i), mesh.Y(i));
    end
    fprintf(fid, '\n        </DataArray>\n');
    fprintf(fid, '      </Points>\n');
    
    % Point Data (Velocity, Pressure)
    fprintf(fid, '      <PointData Vectors="velocity" Scalars="pressure">\n');
    fprintf(fid, '        <DataArray type="Float32" Name="velocity" NumberOfComponents="3" format="ascii">\n');
    for i = 1:mesh.n_nodes
        fprintf(fid, '%.5f %.5f 0.0 ', u_flat(i), v_flat(i));
    end
    fprintf(fid, '\n        </DataArray>\n');
    
    fprintf(fid, '        <DataArray type="Float32" Name="pressure" format="ascii">\n');
    % Note: Pressure might need interpolation if size mismatches (Np vs Nn)
    % For modes, pressure is often ignored.
    for i = 1:mesh.n_nodes
        fprintf(fid, '0.0 '); 
    end
    fprintf(fid, '\n        </DataArray>\n');
    fprintf(fid, '      </PointData>\n');
    
    % Cells (Connectivity) - THIS RELIES ON YOUR MESH STRUCTURE
    fprintf(fid, '      <Cells>\n');
    fprintf(fid, '        <DataArray type="Int32" Name="connectivity" format="ascii">\n');
    for e = 1:mesh.n_elem
        % Assuming mesh.elem contains node indices
        fprintf(fid, '%d %d %d %d ', mesh.elem(e,:)-1); 
    end
    fprintf(fid, '\n        </DataArray>\n');
    
    fprintf(fid, '        <DataArray type="Int32" Name="offsets" format="ascii">\n');
    for e = 1:mesh.n_elem
        fprintf(fid, '%d ', e*4);
    end
    fprintf(fid, '\n        </DataArray>\n');
    
    fprintf(fid, '        <DataArray type="UInt8" Name="types" format="ascii">\n');
    for e = 1:mesh.n_elem
        fprintf(fid, '9 '); % VTK_QUAD
    end
    fprintf(fid, '\n        </DataArray>\n');
    fprintf(fid, '      </Cells>\n');
    
    fprintf(fid, '    </Piece>\n');
    fprintf(fid, '  </UnstructuredGrid>\n');
    fprintf(fid, '</VTKFile>\n');
    fclose(fid);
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





