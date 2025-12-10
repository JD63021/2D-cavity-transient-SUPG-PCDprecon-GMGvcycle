function x = v_cycle(mg, lvl, b, x)
    b = reshape(b, [], 1); x = reshape(x, [], 1);
    L = mg.levels{lvl};
    if lvl == mg.num_levels, x = L.LU \ b; x = reshape(x, [], 1); return; end
    x = smooth_chebyshev(L.A, b, x, 2, L.lambda_max);
    r = b - L.A * x;
    if ~isempty(L.p_pin), r(L.p_pin) = 0; end
    rc = mg.levels{lvl+1}.R * r;
    xc = zeros(size(rc)); xc = v_cycle(mg, lvl+1, rc, xc);
    x = x + mg.levels{lvl+1}.P * xc;
    x = smooth_chebyshev(L.A, b, x, 2, L.lambda_max);
end

