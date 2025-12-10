function P1 = build_prolongation_1d(Nc)
    Nf = 2*Nc; P1 = spalloc(Nf+1, Nc+1, 3*(Nf+1));
    for i = 1:Nc, c_idx = i; f_idx_L = 2*i-1; f_idx_M = 2*i; P1(f_idx_L, c_idx) = 1.0; P1(f_idx_M, c_idx) = 0.5; end
    for i=1:Nc, P1(2*i, i+1) = 0.5; P1(2*i+1, i+1) = 1.0; end
end