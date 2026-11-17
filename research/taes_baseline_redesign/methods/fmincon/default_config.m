function cfg = default_config(overrides)
cfg=struct('alpha',6,'outer',2,'inner',60,'OptimalityTolerance',1e-6,...
    'ConstraintTolerance',1e-8,'StepTolerance',1e-10,'MaxIterations',100,...
    'MaxFunctionEvaluations',1000,'MaxTotalSeconds',60);
if nargin
    keys=fieldnames(overrides);
    for i=1:numel(keys)
        assert(isfield(cfg,keys{i}),['Unknown option: ' keys{i}]); cfg.(keys{i})=overrides.(keys{i});
    end
end
assert(cfg.alpha==6,'This comparison fixes alpha=6');
for name={'outer','inner','MaxIterations','MaxFunctionEvaluations'}
    v=cfg.(name{1}); assert(isscalar(v)&&isfinite(v)&&v>=1&&v==fix(v),'Invalid count');
end
for name={'OptimalityTolerance','ConstraintTolerance','StepTolerance','MaxTotalSeconds'}
    v=cfg.(name{1}); assert(isscalar(v)&&isfinite(v)&&v>0,'Invalid tolerance');
end
end
