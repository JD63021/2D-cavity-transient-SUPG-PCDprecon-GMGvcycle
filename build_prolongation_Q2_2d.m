function P = build_prolongation_Q2_2d(Nc_x, Nc_y)
    Px = build_prolongation_Q2_1d(Nc_x); Py = build_prolongation_Q2_1d(Nc_y); P = kron(Py, Px);
end
