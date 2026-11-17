function [ctx,pg] = make_context(y,x,k,cfg,initial)
% Generate the existing PG numerical penalty path, never a Proposed seed.
if nargin<4,cfg=default_config();else,cfg=default_config(cfg);end
y=y(:);x=x(:);M=numel(x);
assert(M>0&&numel(y)>=M&&all(isfinite([x;y]))&&sum(abs(x).^2)>0,'Invalid arrays');
assert(isscalar(k)&&k==fix(k)&&k>=0&&k<=numel(y)-M,'Delay is zero-based');
window=y(k+1:k+M); started=tic;
if nargin<5
    z=window.*conj(x); phase=angle(sum(z.^4))/4; z=z*exp(-1i*phase);
    initial=sign(real(z))+1i*sign(imag(z));initial(initial==0)=1;
else
    initial=initial(:);assert(numel(initial)==M&&all(isfinite(initial)),'Invalid explicit initial');
end
m=initial; g=sum(conj(m).*conj(x).*window)/(sum(conj(m).*abs(x).^2.*m)+1e-8);g0=g;
rho=linspace(-1,5,cfg.inner);if cfg.inner==1,rho=-1;end % NumPy linspace convention
lambda_path=zeros(cfg.outer,cfg.inner);gains=zeros(cfg.outer,1);trace=struct([]);
for pass=1:cfg.outer
    gains(pass)=g; C=abs(g)^2*max(abs(x).^2)+4*cfg.alpha+1e-8;
    for step=1:cfg.inner
        lambda=rho(step)*C/2-1;lambda_path(pass,step)=lambda;
        [before,h]=objective_gradient([real(m);imag(m)],window,x,g,lambda,cfg.alpha);
        gradient=h(1:M)+1i*h(M+1:end);
        m=m-(1/(C+abs(lambda)+1e-8))*gradient;rotated=exp(1i*pi/4)*m;bound=sqrt(2)/2;
        m=exp(-1i*pi/4)*(max(-bound,min(bound,real(rotated)))+1i*max(-bound,min(bound,imag(rotated))));
        trace(end+1)=struct('pass',pass,'step',step,'lambda',lambda,'gain',g,...
            'before',before,'after',objective_gradient([real(m);imag(m)],window,x,g,lambda,cfg.alpha)); %#ok<AGROW>
    end
    g=sum(conj(m).*conj(x).*window)/(sum(conj(m).*abs(x).^2.*m)+1e-8);
end
elapsed=toc(started);
ctx=struct('y',y,'x',x,'k',k,'m0',initial,'g0',g0,'cfg',cfg,'lambda_path',lambda_path,...
    'reference_pass_gains',gains,'comparison_gain',g,'preparation_seconds',elapsed,'preparation_gradients',cfg.outer*cfg.inner);
pg=evaluate_output(y,x,k,m,g,lambda_path(end,end),cfg.alpha);
pg.trace=trace;pg.seconds=elapsed;pg.gradients=cfg.outer*cfg.inner;
elapsed=toc(started);ctx.preparation_seconds=elapsed;pg.seconds=elapsed;
pg.function_evaluations=2*cfg.outer*cfg.inner+1;pg.gradient_evaluations=cfg.outer*cfg.inner;
end
