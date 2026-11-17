function [f,grad] = objective_gradient(z,y,x,g,lambda,alpha)
% Real gradient of the exact paper objective, not twice its real gradient.
if nargin<6, alpha=6; end
x=x(:); y=y(:); z=z(:); M=numel(x);
assert(isreal(z)&&numel(z)==2*M&&numel(y)==M&&M>0,'Invalid real/complex shapes');
assert(all(isfinite([z;y;x;g;lambda;alpha]))&&isreal(lambda)&&isreal(alpha)&&alpha>=0,'Invalid values');
m=z(1:M)+1i*z(M+1:end); residual=y-g*x.*m;
dm=diff(m); dtd=zeros(M,1);
if M>1
    dtd(1)=m(1)-m(2); dtd(end)=m(end)-m(end-1);
    if M>2, dtd(2:end-1)=2*m(2:end-1)-m(1:end-2)-m(3:end); end
end
f=.5*sum(abs(residual).^2)+alpha/2*sum(abs(dm).^2)-lambda/2*sum(abs(m).^2);
if nargout>1
    h=abs(g)^2*abs(x).^2.*m-conj(g)*(conj(x).*y)+alpha*dtd-lambda*m;
    grad=[real(h);imag(h)];
end
end
