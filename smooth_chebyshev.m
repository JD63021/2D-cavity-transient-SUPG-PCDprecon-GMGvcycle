function x = smooth_chebyshev(A, b, x, steps, lambda_max)
    r = b - A*x; D_inv = 1./diag(A); D_inv(isinf(D_inv)) = 0; omega = 2/3; 
    for k = 1:steps, x = x + omega * (D_inv .* r); if k < steps, r = b - A*x; end, end
end