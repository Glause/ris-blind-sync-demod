function x_star = bisection(v, d, k, rho, epsilon)
    % Algorithm 1: Bisection for computing prox_{\rho g}(v)
    %
    % Inputs:
    %   v: vector of size n, input vector from ADMM iteration
    %   d: vector of size n, weighted degree vector of the graph
    %   k: integer, target subgraph size
    %   rho: scalar, penalty parameter (> 0)
    %   epsilon: scalar, tolerance for convergence
    %
    % Output:
    %   x_star: vector of size n, solution x^* satisfying sum(x_star) = k

    n = length(v);
    
    % Step 1: 初始化二分查找的上下界
    v_l = min(d + rho * v) - 1;
    v_u = max(d + rho * v);
    
    % 定义 phi 函数
    phi = @(v_val) sum(max(min(v + (1/rho) * (d - v_val), 1), 0)) - k;
    
    % Step 2: 二分查找
    while abs(phi(v_l) - phi(v_u)) > epsilon
        v_c = (v_l + v_u) / 2;  % 计算中点
        phi_vc = phi(v_c);
        
        if phi_vc > 0
            v_l = v_c;  % 如果 phi(v_c) > 0，解在右半部分
        else
            v_u = v_c;  % 如果 phi(v_c) <= 0，解在左半部分
        end
    end
    
    % Step 3: 使用最终的 v_c 计算 x_star
    v_c = (v_l + v_u) / 2;  % 取最后的中间值作为 v^*
    x_star = max(min(v + (1/rho) * (d - v_c), 1), 0);
end
