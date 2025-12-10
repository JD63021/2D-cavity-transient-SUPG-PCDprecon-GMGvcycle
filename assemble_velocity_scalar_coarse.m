function K = assemble_velocity_scalar_coarse(Nx, Ny, Xc, Yc, dt, is_bdf2)
    nx = 2*Nx+1; ny = 2*Ny+1; Nn = nx*ny; K = spalloc(Nn, Nn, Nn*9);
    
    if is_bdf2, alpha_t = 1.5; else, alpha_t = 1.0; end
    
    phi2  = @(xi) [ 2*xi.^2 - 3*xi + 1 ; 4*xi - 4*xi.^2 ; 2*xi.^2 - xi ]; dphi2 = @(xi) [ 4*xi - 3 ; 4 - 8*xi ; 4*xi - 1 ];
    gp = 0.5*([-sqrt(3/5), 0, sqrt(3/5)]+1); gw = 0.5*[5/9, 8/9, 5/9];
    M2=zeros(3); K2=zeros(3); for g=1:3, M2=M2+(phi2(gp(g))*phi2(gp(g))')*gw(g); K2=K2+(dphi2(gp(g))*dphi2(gp(g))')*gw(g); end
    for ey=1:Ny, hy=Yc(ey+1)-Yc(ey); 
    for ex=1:Nx, hx=Xc(ex+1)-Xc(ex); 
        ix = [2*ex-1, 2*ex, 2*ex+1]; iy = [2*ey-1, 2*ey, 2*ey+1];
        [II,JJ] = ndgrid(ix,iy); idx = II(:) + (JJ(:)-1)*nx;
        Kxx = kron(M2, K2) * (hy/hx); Kyy = kron(K2, M2) * (hx/hy);
        M_loc = (alpha_t/dt) * (hx*hy) * kron(M2, M2); % Scaled by BDF coeff
        Ke = M_loc + (Kxx + Kyy); 
        K(idx,idx) = K(idx,idx) + Ke;
    end,end
    [Ix, Iy] = ndgrid(1:nx, 1:ny); nodes = (Ix(:)) + (Iy(:)-1)*nx;
    is_bdry = (Ix==1 | Ix==nx | Iy==1 | Iy==ny); bdry_nodes = nodes(is_bdry);
    K(bdry_nodes, :) = 0; K = K + sparse(bdry_nodes, bdry_nodes, 1, Nn, Nn);
end

