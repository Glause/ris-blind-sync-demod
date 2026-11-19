function x = compareabc(a,b,c)
N = length(a);
x = zeros(N,1);
for ii = 1:N
    if a(ii) < b
        x(ii) = b;
    end
    if a(ii) > c(ii)
        x(ii) = c(ii);
    end
    if (a(ii)>=b)&&(a(ii)<=c(ii))
        x(ii) = a(ii);
    end
end

end