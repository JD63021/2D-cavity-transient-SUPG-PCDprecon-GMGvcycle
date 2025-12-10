function mg_struct = setup_gmg_levels(A_fine, Nx, Ny, Xc, Yc, type, p_pin)
    levels = {};
    lvl.A = A_fine; lvl.Nx = Nx; lvl.Ny = Ny; lvl.p_pin = p_pin;
    try opts.tol=1e-2; opts.maxit=15; opts.disp=0; lvl.lambda_max = abs(eigs(A_fine, 1, 'lm', opts))*1.1; catch; lvl.lambda_max = norm(A_fine, 1); end
    levels{1} = lvl;
    current_Nx = Nx; current_Ny = Ny; current_Xc = Xc; current_Yc = Yc;
    level_idx = 1;
    while current_Nx > 2
        level_idx = level_idx + 1;
        next_Nx = current_Nx / 2; next_Ny = current_Ny / 2;
        next_Xc = current_Xc(1:2:end); next_Yc = current_Yc(1:2:end);
        if strcmp(type, 'mass')
            A_coarse = assemble_pressure_matrix(next_Nx, next_Ny, next_Xc, next_Yc, 'mass');
        else
            A_coarse = assemble_pressure_matrix(next_Nx, next_Ny, next_Xc, next_Yc, 'laplacian');
        end
        p_pin_coarse = [];
        if ~isempty(p_pin)
             p_pin_coarse = sub2ind([next_Nx+1, next_Ny+1], round(next_Nx/2)+1, round(next_Ny/2)+1);
            A_coarse(p_pin_coarse,:) = 0; A_coarse(:,p_pin_coarse) = 0; A_coarse(p_pin_coarse,p_pin_coarse) = 1;
        end
        lvl_c.A = A_coarse; lvl_c.p_pin = p_pin_coarse;
        lvl_c.P = build_prolongation_2d(next_Nx, next_Ny); lvl_c.R = lvl_c.P';
        try lvl_c.lambda_max = abs(eigs(A_coarse, 1, 'lm', opts))*1.1; catch; lvl_c.lambda_max = norm(A_coarse, 1); end
        if next_Nx == 2 || next_Nx == 1, lvl_c.LU = decomposition(A_coarse, 'lu'); end
        levels{level_idx} = lvl_c;
        current_Nx = next_Nx; current_Ny = next_Ny; current_Xc = next_Xc; current_Yc = next_Yc;
    end
    mg_struct.levels = levels; mg_struct.num_levels = level_idx;
end

