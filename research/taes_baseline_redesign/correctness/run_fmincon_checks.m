function run_fmincon_checks(output_dir)
% All cases are independent algebraic arrays. Never opens a test archive.
base=fileparts(fileparts(mfilename('fullpath')));addpath(fullfile(base,'methods','fmincon'));
if ~exist(output_dir,'dir'),mkdir(output_dir);end
report=struct('scope','independent algebraic checks only','MATLAB',version,'optim',ver('optim'),...
    'fmincon_path',which('fmincon'),'licensed',license('test','Optimization_Toolbox'));
report.gradient=check_fmincon_gradient();report.constraints=check_fmincon_constraints();
fixture=fullfile(base,'reports','fmincon_python_control.json');
if exist(fixture,'file'),check_cross_language_control(fixture);report.cross_language_control='passed';end
if isempty(report.fmincon_path)||~report.licensed
    report.status='BLOCKED_NATIVE_FMINCON_UNAVAILABLE';write_json(fullfile(output_dir,'matlab_checks.json'),report);return
end
report.small=check_fmincon_vs_exhaustive();
rng(20261117,'twister');M=320;x=exp(1i*randn(M,1));y=randn(M+2,1)+1i*randn(M+2,1);
t=tic;[ctx,pg]=make_context(y,x,1,default_config());fm=fmincon_expp(ctx);
w=whos('ctx','pg','fm','x','y');
cpu=getenv('PROCESSOR_IDENTIFIER');
if isempty(cpu)&&exist('/proc/cpuinfo','file')
    match=regexp(fileread('/proc/cpuinfo'),'model name\s*:\s*([^\n]+)','tokens','once');
    if ~isempty(match),cpu=match{1};end
end
report.profile=struct('M',M,'real_variables',640,'linear_inequalities',1280,...
    'total_wall_seconds',toc(t),'PG',pg,'FMINCON',fm,'retained_array_bytes',sum([w.bytes]),...
    'memory_scope','whos retained arrays only; solver native peak unavailable',...
    'CPU',cpu,'max_computational_threads',maxNumCompThreads,'OMP_threads',getenv('OMP_NUM_THREADS'),...
    'MKL_threads',getenv('MKL_NUM_THREADS'),'language','MATLAB','global_optimum_claim',false);
report.status='EXECUTED_REVIEW_EXITFLAGS_NOT_GLOBAL_CERTIFICATES';
save(fullfile(output_dir,'matlab_results.mat'),'report','-v7');
write_json(fullfile(output_dir,'matlab_checks.json'),report);
assert(all([report.small.output_valid]),'Native output checks failed; evidence saved');
end

function write_json(path,value)
fid=fopen(path,'w');assert(fid>=0,'Cannot write report');cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(portable(value)));
end

function out=portable(value)
if isstruct(value)
    out=value;fields=fieldnames(value);
    for i=1:numel(value),for j=1:numel(fields),out(i).(fields{j})=portable(value(i).(fields{j}));end,end
elseif iscell(value),out=cellfun(@portable,value,'UniformOutput',false);
elseif isnumeric(value)&&~isreal(value),out=struct('real',real(value),'imag',imag(value));
else,out=value;end
end
