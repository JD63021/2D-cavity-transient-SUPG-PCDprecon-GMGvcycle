function mg_struct = setup_gmg_vector_levels(F_coupled, Nx, Ny, Xc, Yc, Nn, Ux, Uy, dt, is_bdf2)
    levels = {};
    A_scalar = F_coupled(1:Nn, 1:Nn); 
    lvl.type = 'fine_scalar'; lvl.A_scalar = A_scalar;
    try opts.tol=1e-2; opts.maxit=15; opts.disp=0; lvl.lambda_max = abs(eigs(A_scalar, 1, 'lm', opts))*1.1; catch; lvl.lambda_max = norm(A_scalar, 1); end
    lvl.Nx = Nx; lvl.Ny = Ny; lvl.Nn = Nn;
    levels{1} = lvl;
    current_Nx = Nx; current_Ny = Ny; current_Xc = Xc; current_Yc = Yc;
    cur_Ux = Ux; cur_Uy = Uy;
    level_idx = 1;
    while current_Nx > 2
        level_idx = level_idx + 1;
        next_Nx = current_Nx / 2; next_Ny = current_Ny / 2;
        next_Xc = current_Xc(1:2:end); next_Yc = current_Yc(1:2:end);
        [next_Ux, next_Uy] = restrict_velocity_Q2_components(cur_Ux, cur_Uy, current_Nx, current_Ny);
        P_scalar = build_prolongation_Q2_2d(next_Nx, next_Ny);
        lvl_c.P_scalar = P_scalar; lvl_c.R_scalar = P_scalar'; lvl_c.Nn = size(P_scalar, 2); 
        if next_Nx == 2
            lvl_c.type = 'coarse_coupled';
            lvl_c.A_coupled = assemble_coupled_coarse(next_Nx, next_Ny, next_Xc, next_Yc, next_Ux, next_Uy, dt, is_bdf2);
            lvl_c.LU = decomposition(lvl_c.A_coupled, 'lu');
        else
            lvl_c.type = 'fine_scalar';
            lvl_c.A_scalar = assemble_velocity_scalar_coarse(next_Nx, next_Ny, next_Xc, next_Yc, dt, is_bdf2);
            try lvl_c.lambda_max = abs(eigs(lvl_c.A_scalar, 1, 'lm', opts))*1.1; catch; lvl_c.lambda_max = norm(lvl_c.A_scalar, 1); end
        end
        levels{level_idx} = lvl_c;
        current_Nx = next_Nx; current_Ny = next_Ny; current_Xc = next_Xc; current_Yc = next_Yc;
        cur_Ux = next_Ux; cur_Uy = next_Uy;
    end
    mg_struct.levels = levels; mg_struct.num_levels = level_idx;
end
