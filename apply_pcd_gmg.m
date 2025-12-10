function y = apply_pcd_gmg(v, D)
  vu = v(D.iu); vu = reshape(vu, [], 1); vp = v(D.ip); vp = reshape(vp, [], 1);
  yu = v_cycle_vector(D.gmg_Vel, 1, vu, zeros(size(vu)));
  rhs_p = vp - D.B * yu;
  t1 = v_cycle(D.gmg_Shat, 1, rhs_p, zeros(size(rhs_p)));
  t2 = D.Ap * t1;
  yp = v_cycle(D.gmg_Mp, 1, t2, zeros(size(t2)));
  y = zeros(size(v)); y(D.iu) = yu; y(D.ip) = -yp;
end