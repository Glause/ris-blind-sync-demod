function check_cross_language_control(path)
% Run in MATLAB to verify its PG port against exported ORIGINAL Python kernel.
fixture=jsondecode(fileread(path));
for i=1:numel(fixture.cases)
    c=fixture.cases(i);x=decode(c.x);y=decode(c.y);
    [ctx,pg]=make_context(y,x,0,default_config(),decode(c.initial));
    assert(abs(ctx.g0-decode(c.g0))<1e-10,'Initial gain mismatch');
    assert(max(abs(ctx.lambda_path(:)-c.lambda_path(:)))<1e-8,'Lambda path mismatch');
    assert(max(abs(pg.continuous-decode(c.native_continuous)))<1e-8,'Native PG output mismatch');
    assert(abs(pg.internal_gain-decode(c.native_gain))<1e-8,'Native gain mismatch');
end
end
function x=decode(a)
x=a.real+1i*a.imag;x=x(:);
end
