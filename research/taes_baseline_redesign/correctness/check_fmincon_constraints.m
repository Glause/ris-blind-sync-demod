function report = check_fmincon_constraints()
rng(21,'twister');count=0;
for M=[1 2 4 320]
    [A,b]=build_diamond_constraints(M);assert(isequal(size(A),[4*M 2*M])&&nnz(A)==8*M);
    for k=1:100
        z=2.4*rand(2*M,1)-1.2;
        assert(all(A*z<=b)==all(abs(z(1:M))+abs(z(M+1:end))<=1));count=count+1;
    end
    assert(max(A*(.7*ones(2*M,1))-b)>0,'Incorrect square/circle domain');
end
report=struct('domain_cases',count,'M320_variables',640,'M320_inequalities',1280);
end
