%% ====== PCD BUILDER (2D ADAPTED BDF2) ======
function [Mfun, data] = make_pcd_2d_supg_gmg(K, Kp, Mp, Rup, Ux, Uy, mesh, fem, mu, p_pin, rho, CI, dt, is_bdf2)
  Xc=mesh.Xc; Yc=mesh.Yc; Nx=mesh.Nx; Ny=mesh.Ny;
  Nn=mesh.Nn; Np=mesh.Np; 
  offUx=0; offUy=Nn; offP=2*Nn;
  Ph1=fem.Ph1; DPh1=fem.DPh1; gw=fem.gw;
  
  if is_bdf2, time_fac_tau = 3.0; alpha_t = 1.5; else, time_fac_tau = 2.0; alpha_t = 1.0; end
  
  iu = [offUx+(1:Nn), offUy+(1:Nn)];
  ip = offP+(1:Np);
  
  Fhat = K(iu,iu); 
  B    = K(ip,iu);
  
  % Build VECTOR GMG hierarchy (2D) - Pass is_bdf2
  data.gmg_Vel = setup_gmg_vector_levels(Fhat, Nx, Ny, Xc, Yc, Nn, Ux, Uy, dt, is_bdf2);
  
  % Pressure Preconditioner Setup (PCD)
  dMp_proj = decomposition(Mp, 'chol');
  apx = dMp_proj \ (Rup*Ux(:)); apy = dMp_proj \ (Rup*Uy(:));
  
  Ap = spalloc(Np,Np, Np*9);
  M1 = fem.M1; K1 = fem.K1;
  
  for ey=1:Ny, hy=Yc(ey+1)-Yc(ey); Jy=[ey,ey+1];
  for ex=1:Nx, hx=Xc(ex+1)-Xc(ex); Jx=[ex,ex+1];
      [IIp,JJp]=ndgrid(Jx,Jy); NlocP=IIp(:)+(JJp(:)-1)*(Nx+1);
      u_elem=apx(NlocP); v_elem=apy(NlocP);
      
      Kpx=kron(M1,K1)*(hy/hx); Kpy=kron(K1,M1)*(hx/hy);
      Kp_e=Kpx+Kpy;
      
      h_iso=sqrt(hx*hy); u_mag=sqrt(mean(u_elem.^2+v_elem.^2))+1e-12;
      
      % Update tau calculation in preconditioner for BDF2
      inv2=(time_fac_tau/dt)^2 + (rho*(2*u_mag/h_iso))^2+(CI^2)*(mu^2)*((2/hx)^4+(2/hy)^4); 
      tau_supg=1.0/sqrt(inv2+eps);
      
      Ape=zeros(4,4);
      for gy=1:numel(gw), py=Ph1(:,gy); dpy=DPh1(:,gy);
      for gx=1:numel(gw), px=Ph1(:,gx); dpx=DPh1(:,gx);
          idx=1; val_u=0; val_v=0;
          for j=1:2,for i=1:2, b=px(i)*py(j); val_u=val_u+u_elem(idx)*b; val_v=val_v+v_elem(idx)*b; idx=idx+1; end,end
          wJ=gw(gx)*gw(gy)*hx*hy;
          
          Px=px*px.'; Py=py*py.'; Dkx=px*dpx.'; Dky=py*dpy.';
          
          MatAdv=(val_u/hx)*kron(Py,Dkx)+(val_v/hy)*kron(Dky,Px);
          
          dNx=kron(py,dpx); dNy=kron(dpy,px);
          ST=(val_u/hx)*dNx+(val_v/hy)*dNy;
          
          N_vec = kron(py, px);
          
          % Note: Reaction term in PCD scaled by alpha_t for BDF2
          Ape = Ape + wJ * ( MatAdv + tau_supg * (ST * ST.') + tau_supg * (rho * alpha_t/dt) * (ST * N_vec.') );
      end,end
      Ap(NlocP,NlocP)=Ap(NlocP,NlocP)+(mu*Kp_e+Ape);
  end,end
  
  % Inverse mass term scaled by alpha_t for BDF2
  Ap = Ap + (alpha_t/dt) * Mp;
  
  Ap(p_pin,:) = 0; Ap(:,p_pin) = 0; Ap(p_pin,p_pin) = 1;
  data.gmg_Ap = setup_gmg_levels(Ap, Nx, Ny, Xc, Yc, 'general', p_pin);
  data.gmg_Mp = setup_gmg_levels(Mp, Nx, Ny, Xc, Yc, 'mass', p_pin);
  data.gmg_Shat = setup_gmg_levels(Kp, Nx, Ny, Xc, Yc, 'laplacian', p_pin);
  data.iu = iu; data.ip = ip; data.B = B; data.Ap = Ap;
  
  Mfun = @(v) apply_pcd_gmg(v, data);
end
