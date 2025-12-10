function Uc = restrict_velocity_Q2(Uf, Nf_x, Nf_y)
    Uf_2d = reshape(Uf, 2*Nf_x+1, 2*Nf_y+1); Uc_2d = Uf_2d(1:2:end, 1:2:end); Uc = Uc_2d(:);
end
