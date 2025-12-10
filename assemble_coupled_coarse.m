function K = assemble_coupled_coarse(Nx, Ny, Xc, Yc, Ux, Uy, dt, is_bdf2)
    nx = 2*Nx + 1;  ny = 2*Ny + 1; Nn = nx*ny; ndof_v = 2*Nn;
    Re_book = 400; L_domain = 1; mu = L_domain / Re_book; rho = 1.0; gamma_gd = 0; CI = 4;
    
    if is_bdf2, time_fac = 3.0; alpha_t = 1.5; else, time_fac = 2.0; alpha_t = 1.0; end
    
    K = spalloc(ndof_v, ndof_v, ndof_v * 50);
    phi2  = @(xi) [ 2*xi.^2 - 3*xi + 1 ; 4*xi - 4*xi.^2 ; 2*xi.^2 - xi ]; dphi2 = @(xi) [ 4*xi - 3 ; 4 - 8*xi ; 4*xi - 1 ];
    gp = 0.5*([-sqrt(3/5), 0, sqrt(3/5)]+1); gw = 0.5*[5/9, 8/9, 5/9]; ng = 3;
    M2=zeros(3); K2=zeros(3); G2=zeros(3); GT2=zeros(3);
    for g=1:3, M2 = M2 + (phi2(gp(g))*phi2(gp(g))')*gw(g); K2 = K2 + (dphi2(gp(g))*dphi2(gp(g))')*gw(g);
        G2 = G2 + (phi2(gp(g))*dphi2(gp(g))')*gw(g); GT2 = GT2 + (dphi2(gp(g))*phi2(gp(g))')*gw(g); end
    Ph  = zeros(3, ng); DPh = zeros(3, ng); for g=1:ng, Ph(:,g)=phi2(gp(g)); DPh(:,g)=dphi2(gp(g)); end
    for ey = 1:Ny, hy = Yc(ey+1) - Yc(ey); 
    for ex = 1:Nx, hx = Xc(ex+1) - Xc(ex); 
        ix = [2*ex-1, 2*ex, 2*ex+1]; iy = [2*ey-1, 2*ey, 2*ey+1];
        [II,JJ] = ndgrid(ix,iy); Nloc = II(:) + (JJ(:)-1)*nx;
        dUx = Nloc; dUy = Nn + Nloc;
        u_loc = Ux(Nloc); v_loc = Uy(Nloc);
        Kxx = kron(M2, K2) * (hy/hx); Kyy = kron(K2, M2) * (hx/hy);
        Kvisc = mu * (Kxx + Kyy);
        Mxx = (rho*alpha_t/dt) * (hx*hy) * kron(M2, M2); % Scaled Mass
        Kgd_xx = gamma_gd * (hy/hx) * kron(M2, K2); Kgd_yy = gamma_gd * (hx/hy) * kron(K2, M2);
        Kgd_xy = gamma_gd * kron(GT2, G2); Kgd_yx = gamma_gd * kron(G2, GT2);
        Ke_adv = zeros(9,9); Ke_supg = zeros(9,9);
        h_iso = sqrt(hx*hy); u_mag = sqrt(mean(u_loc(:).^2 + v_loc(:).^2)) + 1e-12;
        inv2  = (time_fac/dt)^2 + (rho*(2*u_mag/h_iso))^2 + (CI^2)*(mu^2)*((2/hx)^4 + (2/hy)^4); tau   = 1.0/sqrt(inv2 + eps);
        for gy = 1:ng, py = Ph(:,gy); dpy = DPh(:,gy);
        for gx = 1:ng, px = Ph(:,gx); dpx = DPh(:,gx);
            val_u = 0; val_v = 0; idx_q = 1;
            for j=1:3,for i=1:3, bval = px(i)*py(j); val_u = val_u + u_loc(idx_q)*bval; val_v = val_v + v_loc(idx_q)*bval; idx_q = idx_q + 1; end,end
            wJ = gw(gx)*gw(gy) * hx*hy;
            dNx = kron(py, dpx) / hx; dNy = kron(dpy, px) / hy;
            N   = kron(py, px);
            L_vel = val_u * dNx + val_v * dNy;
            Ke_adv = Ke_adv + wJ * rho * (L_vel * N.');
            Ke_supg = Ke_supg + wJ * tau * (L_vel * L_vel.') + wJ * (rho*alpha_t/dt) * ((tau * L_vel) * N.');
        end,end
        K(dUx,dUx) = K(dUx,dUx) + Mxx + Kvisc + Kgd_xx + Ke_adv + Ke_supg;
        K(dUy,dUy) = K(dUy,dUy) + Mxx + Kvisc + Kgd_yy + Ke_adv + Ke_supg;
        K(dUx,dUy) = K(dUx,dUy) + Kgd_xy; K(dUy,dUx) = K(dUy,dUx) + Kgd_yx;
    end,end
    [Ix, Iy] = ndgrid(1:nx, 1:ny); nodes = (Ix(:)) + (Iy(:)-1)*nx;
    is_bdry = (Ix==1 | Ix==nx | Iy==1 | Iy==ny); bdry_nodes = nodes(is_bdry);
    all_bdry = [bdry_nodes; Nn + bdry_nodes];
    K(all_bdry, :) = 0; K = K + sparse(all_bdry, all_bdry, 1, ndof_v, ndof_v);
end

