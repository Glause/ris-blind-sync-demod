function out = evaluate_output(y,x,k,m,g,lambda,alpha)
% k is zero-based. Native real-axis-first tie convention is preserved.
y=y(:);x=x(:);m=m(:);M=numel(x);window=y(k+1:k+M);
hard=zeros(M,1); isrealaxis=abs(real(m))>=abs(imag(m));
hard(isrealaxis)=sign(real(m(isrealaxis)));
hard(~isrealaxis)=1i*sign(imag(m(~isrealaxis))); hard(hard==0)=1;
t=x.*hard; d=sum(abs(t).^2); assert(d>0&&isfinite(d),'Zero reference energy');
ghat=sum(conj(t).*window)/d;
reconstructed=zeros(size(y));reconstructed(k+1:k+M)=ghat*t;
out=struct('continuous',m,'internal_gain',g,'hard',hard,'refit_gain',ghat,...
    'discrete_full_objective',.5*sum(abs(y-reconstructed).^2)+alpha/2*sum(abs(diff(hard)).^2),...
    'continuous_objective',objective_gradient([real(m);imag(m)],window,x,g,lambda,alpha));
end
