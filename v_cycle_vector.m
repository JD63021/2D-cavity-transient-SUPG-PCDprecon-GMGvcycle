function x = v_cycle_vector(mg, lvl, b, x)
    L = mg.levels{lvl};
    if strcmp(L.type, 'coarse_coupled'), x = L.LU \ b; return; end
    Nn = L.Nn; bx = b(1:Nn); by = b(Nn+1:2*Nn); xx = x(1:Nn); xy = x(Nn+1:2*Nn);
    xx = smooth_chebyshev(L.A_scalar, bx, xx, 2, L.lambda_max); xy = smooth_chebyshev(L.A_scalar, by, xy, 2, L.lambda_max);
    rx = bx - L.A_scalar * xx; ry = by - L.A_scalar * xy;
    rxc = mg.levels{lvl+1}.R_scalar * rx; ryc = mg.levels{lvl+1}.R_scalar * ry;
    bc = [rxc; ryc]; xc = zeros(size(bc)); xc = v_cycle_vector(mg, lvl+1, bc, xc);
    Nnc = mg.levels{lvl+1}.Nn; cxc = xc(1:Nnc); cyc = xc(Nnc+1:2*Nnc);
    xx = xx + mg.levels{lvl+1}.P_scalar * cxc; xy = xy + mg.levels{lvl+1}.P_scalar * cyc;
    xx = smooth_chebyshev(L.A_scalar, bx, xx, 2, L.lambda_max); xy = smooth_chebyshev(L.A_scalar, by, xy, 2, L.lambda_max);
    x = [xx; xy];
end
