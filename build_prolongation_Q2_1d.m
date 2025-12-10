function P1 = build_prolongation_Q2_1d(Nc)
    N_coarse = 2*Nc + 1; N_fine = 4*Nc + 1; P1 = spalloc(N_fine, N_coarse, 3*N_fine);
    for e = 1:Nc
        cL = 2*(e-1) + 1; cM = cL+1; cR = cL+2;
        f1 = 4*(e-1) + 1; f2 = f1+1; f3 = f1+2; f4 = f1+3; f5 = f1+4;
        P1(f1, cL) = 1.0; P1(f2, cL) = 0.375; P1(f2, cM) = 0.75; P1(f2, cR) = -0.125;
        P1(f3, cM) = 1.0; P1(f4, cL) = -0.125; P1(f4, cM) = 0.75; P1(f4, cR) = 0.375; P1(f5, cR) = 1.0;
    end
end
