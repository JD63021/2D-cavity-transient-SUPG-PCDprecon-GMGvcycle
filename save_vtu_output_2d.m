function save_vtu_output_2d(Ux, Uy, Pp, mesh, Re, frame)
    [X_mesh, Y_mesh] = ndgrid(mesh.xv, mesh.yv);
    Z_mesh = zeros(size(X_mesh));
    points = [X_mesh(:), Y_mesh(:), Z_mesh(:)];
    
    xp_vec = mesh.xv(1:2:end); yp_vec = mesh.yv(1:2:end);
    P_interp = interpn(xp_vec, yp_vec, Pp, X_mesh, Y_mesh, 'linear');
    
    fields.velocity = [Ux(:), Uy(:), zeros(numel(Ux),1)];
    fields.pressure = P_interp(:);
    
    [I_m, J_m] = ndgrid(1:mesh.nx-1, 1:mesh.ny-1);
    idx_m = @(i,j) i + (j-1)*mesh.nx;
    n1=idx_m(I_m,J_m); n2=idx_m(I_m+1,J_m); n3=idx_m(I_m+1,J_m+1); n4=idx_m(I_m,J_m+1);
    conn = [n1(:), n2(:), n3(:), n4(:)] - 1;
    
    fname = sprintf('nst_2d_opt_bdf2_Re%d_%04d.vtu', Re, frame);
    write_vtu_quad(fname, points, conn, fields);
end
