function out = fmincon_expp(ctx)
% Genuine MATLAB Optimization Toolbox only. No substitute solver is called.
assert(exist('fmincon','file')==2&&license('test','Optimization_Toolbox'),...
    'FMINCON:Unavailable','MATLAB Optimization Toolbox fmincon is required');
cfg=default_config(ctx.cfg);x=ctx.x;M=numel(x);window=ctx.y(ctx.k+1:ctx.k+M);
[A,b]=build_diamond_constraints(M);m=ctx.m0;g=ctx.g0;
options=optimoptions('fmincon','Algorithm','interior-point','SpecifyObjectiveGradient',true,...
    'OptimalityTolerance',cfg.OptimalityTolerance,'ConstraintTolerance',cfg.ConstraintTolerance,...
    'StepTolerance',cfg.StepTolerance,'MaxIterations',cfg.MaxIterations,...
    'MaxFunctionEvaluations',cfg.MaxFunctionEvaluations,'Display','off','UseParallel',false);
trace=struct([]);calls=0;grads=0;diagnostic_calls=0;started=tic;status='completed_local';
initial_violation=max([0;A*[real(m);imag(m)]-b]);
for pass=1:cfg.outer
    for step=1:cfg.inner
        lambda=ctx.lambda_path(pass,step);z0=[real(m);imag(m)];
        before=objective_gradient(z0,window,x,g,lambda,cfg.alpha);diagnostic_calls=diagnostic_calls+1;
        fc=calls;gc=grads;stage=tic;
        [z,fval,flag,output]=fmincon(@counted,z0,A,b,[],[],[],[],[],options);
        elapsed=toc(stage);violation=max([0;A*z-b]);
        trace(end+1)=struct('pass',pass,'step',step,'lambda',lambda,'gain',g,...
            'before',before,'after',fval,'exitflag',flag,'output',output,...
            'constraint_violation',violation,'functions',calls-fc,'gradients',grads-gc,'seconds',elapsed); %#ok<AGROW>
        m=z(1:M)+1i*z(M+1:end);
        if any(~isfinite(z))||violation>cfg.ConstraintTolerance||flag<0
            status='failed_stage';break
        end
        if flag==0,status='stage_budget_exit_feasible';end
    end
    if strcmp(status,'failed_stage'),break,end
    g=sum(conj(m).*conj(x).*window)/(sum(conj(m).*abs(x).^2.*m)+1e-8);
end
out=evaluate_output(ctx.y,x,ctx.k,m,g,lambda,cfg.alpha);
out.status=status;out.trace=trace;out.seconds=toc(started);
out.preparation_seconds=ctx.preparation_seconds;out.total_with_preparation_seconds=out.seconds+ctx.preparation_seconds;
out.function_evaluations=calls;out.gradient_evaluations=grads;out.diagnostic_evaluations=diagnostic_calls+1;
out.initial_violation=initial_violation;out.constraint_violation=max([0;A*[real(m);imag(m)]-b]);
out.global_optimality_certified=false;out.algorithm='interior-point';out.lambda_path=ctx.lambda_path;
    function [f,h] = counted(z)
        calls=calls+1;[f,h]=objective_gradient(z,window,x,g,lambda,cfg.alpha);
        if nargout>1,grads=grads+1;end
    end
end
