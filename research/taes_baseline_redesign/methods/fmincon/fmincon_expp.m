function out = fmincon_expp(ctx)
% Genuine MATLAB Optimization Toolbox only. No substitute solver is called.
assert(exist('fmincon','file')==2&&license('test','Optimization_Toolbox'),...
    'FMINCON:Unavailable','MATLAB Optimization Toolbox fmincon is required');
cfg=default_config(ctx.cfg);x=ctx.x;M=numel(x);window=ctx.y(ctx.k+1:ctx.k+M);
[A,b]=build_diamond_constraints(M);m=ctx.m0;g=ctx.g0;
options=optimoptions('fmincon','Algorithm','interior-point','SpecifyObjectiveGradient',true,...
    'OptimalityTolerance',cfg.OptimalityTolerance,'ConstraintTolerance',cfg.ConstraintTolerance,...
    'StepTolerance',cfg.StepTolerance,'MaxIterations',cfg.MaxIterations,...
    'MaxFunctionEvaluations',cfg.MaxFunctionEvaluations,'Display','off','UseParallel',false,...
    'OutputFcn',@stop_at_budget);
trace=struct([]);calls=0;grads=0;diagnostic_calls=0;started=tic;status='completed_local';
lambda=ctx.lambda_path(1,1);
initial_violation=max([0;A*[real(m);imag(m)]-b]);
for pass=1:cfg.outer
    for step=1:cfg.inner
        if toc(started)+ctx.preparation_seconds>=cfg.MaxTotalSeconds,status='total_time_budget';break,end
        lambda=ctx.lambda_path(pass,step);z0=[real(m);imag(m)];
        before=objective_gradient(z0,window,x,g,lambda,cfg.alpha);diagnostic_calls=diagnostic_calls+1;
        fc=calls;gc=grads;stage=tic;
        try
            [z,fval,flag,output]=fmincon(@counted,z0,A,b,[],[],[],[],[],options);
        catch exception
            z=z0;fval=before;flag=-999;
            output=struct('message',exception.message,'identifier',exception.identifier);
        end
        elapsed=toc(stage);violation=max([0;A*z-b]);
        trace(end+1)=struct('pass',pass,'step',step,'lambda',lambda,'gain',g,...
            'before',before,'after',fval,'exitflag',flag,'output',output,...
            'constraint_violation',violation,'functions',calls-fc,'gradients',grads-gc,'seconds',elapsed); %#ok<AGROW>
        m=z(1:M)+1i*z(M+1:end);
        if any(~isfinite(z))||violation>cfg.ConstraintTolerance||flag<0
            if all(isfinite(z))&&violation<=cfg.ConstraintTolerance&&toc(started)+ctx.preparation_seconds>=cfg.MaxTotalSeconds
                status='total_time_budget';
            else,status='failed_stage';end
            break
        end
        if flag==0,status='stage_budget_exit_feasible';end
    end
    if any(strcmp(status,{'failed_stage','total_time_budget'})),break,end
    g=sum(conj(m).*conj(x).*window)/(sum(conj(m).*abs(x).^2.*m)+1e-8);
end
if any(~isfinite(m))||~isfinite(g)
    out=struct('status','numerical_failure','trace',trace,'continuous',m,'hard',[],...
        'global_optimality_certified',false,'seconds',toc(started));return
end
out=evaluate_output(ctx.y,x,ctx.k,m,g,lambda,cfg.alpha);
out.common_context_continuous_objective=objective_gradient([real(m);imag(m)],window,x,ctx.comparison_gain,lambda,cfg.alpha);
out.status=status;out.trace=trace;out.seconds=toc(started);
out.preparation_seconds=ctx.preparation_seconds;out.total_with_preparation_seconds=out.seconds+ctx.preparation_seconds;
out.function_evaluations=calls;out.gradient_evaluations=grads;out.diagnostic_evaluations=diagnostic_calls+2;
out.initial_violation=initial_violation;out.constraint_violation=max([0;A*[real(m);imag(m)]-b]);
out.continuous_feasible=out.constraint_violation<=cfg.ConstraintTolerance;
if ~out.continuous_feasible,out.status='no_feasible_continuous_output';end
out.global_optimality_certified=false;out.algorithm='interior-point';out.lambda_path=ctx.lambda_path;
    function [f,h] = counted(z)
        calls=calls+1;
        if nargout>1
            [f,h]=objective_gradient(z,window,x,g,lambda,cfg.alpha);grads=grads+1;
        else
            f=objective_gradient(z,window,x,g,lambda,cfg.alpha);
        end
    end
    function stop = stop_at_budget(~,~,~)
        stop=toc(started)+ctx.preparation_seconds>=cfg.MaxTotalSeconds;
    end
end
