
function [rc_u, rc_v] = restrict_velocity_Q2_components(r_u, r_v, Nf_x, Nf_y)
    rc_u = restrict_velocity_Q2(r_u, Nf_x, Nf_y); rc_v = restrict_velocity_Q2(r_v, Nf_x, Nf_y);
end