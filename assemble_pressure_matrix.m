function K = assemble_pressure_matrix(Nx, Ny, Xc, Yc, type)
    Np = (Nx+1)*(Ny+1); K = spalloc(Np, Np, Np*9);
    phi1=@(x)[1-x;x]; dphi1=@(x)[-1;1]; gp=0.5*([-sqrt(3/5),0,sqrt(3/5)]+1); gw=0.5*[5/9,8/9,5/9];
    M1=zeros(2); K1=zeros(2);
    for g=1:3, M1=M1+(phi1(gp(g))*phi1(gp(g))')*gw(g); K1=K1+(dphi1(gp(g))*dphi1(gp(g))')*gw(g); end
    for ey=1:Ny, hy=Yc(ey+1)-Yc(ey); Jy=[ey,ey+1];
    for ex=1:Nx, hx=Xc(ex+1)-Xc(ex); Jx=[ex,ex+1];
        [II,JJ]=ndgrid(Jx,Jy); idx = II(:)+(JJ(:)-1)*(Nx+1);
        if strcmp(type, 'mass'), Ke = (hx*hy) * kron(M1, M1);
        else, Kx = kron(M1, K1)*(hy/hx); Ky = kron(K1, M1)*(hx/hy); Ke = Kx+Ky; end
        K(idx,idx) = K(idx,idx) + Ke;
    end,end
end
