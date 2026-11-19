function report = check_fmincon_gradient()
rng(20261117,'twister'); worst=0; mismatch=0;cases=0;
for M=[1 2 3 4 8]
    x=randn(M,1)+1i*randn(M,1);y=randn(M,1)+1i*randn(M,1);
    u=2*rand(M,1)-1;v=sign(randn(M,1)).*(1-abs(u))*.999999;z=[u;v];
    for g=[0 .7+.5i -1.2i]
        for lambda=[-30 0 40]
            [f,h]=objective_gradient(z,y,x,g,lambda,6);fd=zeros(2*M,1);
            for j=1:2*M
                d=zeros(2*M,1);d(j)=1e-6;
                fd(j)=(real_form(z+d)-real_form(z-d))/(2e-6);
            end
            mismatch=max(mismatch,abs(f-real_form(z)));
            worst=max(worst,max(abs(fd-h)./(1+abs(h))));cases=cases+1;
        end
    end
end
assert(worst<1e-6&&mismatch<1e-9,'Gradient/objective check failed');
report=struct('cases',cases,'max_scaled_gradient_error',worst,'real_complex_error',mismatch);
    function f = real_form(q)
        gx=g*x;B=[diag(real(gx)) -diag(imag(gx));diag(imag(gx)) diag(real(gx))];
        D=diff(eye(M),1,1);T=[D zeros(size(D));zeros(size(D)) D];
        f=.5*norm([real(y);imag(y)]-B*q)^2+3*norm(T*q)^2-lambda/2*norm(q)^2;
    end
end
