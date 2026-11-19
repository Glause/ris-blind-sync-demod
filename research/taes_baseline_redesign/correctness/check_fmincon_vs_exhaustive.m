function rows = check_fmincon_vs_exhaustive()
% Enumeration is diagnostic only and never supplies an optimizer initial point.
rng(41,'twister');rows=struct([]);cfg=default_config(struct('inner',4));
for M=1:4
    x=(.3+rand(M,1)).*exp(1i*randn(M,1));y=randn(M+2,1)+1i*randn(M+2,1);k=1;
    truth=(1i).^randi([0 3],M,1);y(k+1:k+M)=(.8+.2i)*x.*truth+.1*(randn(M,1)+1i*randn(M,1));
    exact=inf;
    for code=0:4^M-1
        digits=zeros(M,1);v=code;
        for j=1:M,digits(j)=mod(v,4);v=floor(v/4);end
        s=(1i).^digits;t=x.*s;g=sum(conj(t).*y(k+1:k+M))/sum(abs(t).^2);
        temp=evaluate_output(y,x,k,s,g,0,6);exact=min(exact,temp.discrete_full_objective);
    end
    for start=1:2
        if start==1,[ctx,pg]=make_context(y,x,k,cfg);
        else,[ctx,pg]=make_context(y,x,k,cfg,exp(1i*randn(M,1)));end
        fm=fmincon_expp(ctx);
        valid=isfield(fm,'discrete_full_objective')&&isfield(fm,'constraint_violation');
        if valid
            valid=fm.constraint_violation<=cfg.ConstraintTolerance&&all(ismember(fm.hard,[1;1i;-1;-1i]))&&fm.discrete_full_objective>=exact-1e-8;
            gap=fm.discrete_full_objective-exact;
        else,gap=NaN;end
        rows(end+1)=struct('M',M,'start',start,'exact_discrete',exact,...
            'output_valid',valid,'fmincon_discrete_gap',gap,...
            'fmincon_accuracy',accuracy(fm.hard,truth),'PG_accuracy',accuracy(pg.hard,truth),...
            'fmincon',fm,'projected_gradient',pg); %#ok<AGROW>
    end
end
function a=accuracy(m,truth)
if numel(m)~=numel(truth),a=NaN;return,end
a=0;for q=[1 1i -1 -1i],a=max(a,mean(abs(q*m-truth)<1e-10));end
end
end
