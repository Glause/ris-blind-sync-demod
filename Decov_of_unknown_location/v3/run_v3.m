% run_v3.m -- V3: PC-Peak objective (fixed inner loop)
% Outer: 1D EXPP-I on w, vc(k)=(x.*m)^H*y^(k)
% Inner: proven LS-EXPP-I from expp_2bit_W.m
% Usage: cd v3; run_v3
this_dir=fileparts(mfilename('fullpath')); addpath(this_dir);
clc; close all; rng(42);
c=3e8; PRT=80e-6; Tp=8e-6; B=10e6; mu=B/Tp;
fs=4*B; Ts=1/fs; M=fix(Tp/Ts); t0=(0:M-1)/M*Tp; N=fix(PRT/Ts);
SNR_dB=0;
R=(rand(1)+5)*1e3; N_delay=round(2*R/c/Ts);
st_lfm=exp(1j*pi*mu*t0.^2);
N_meta=M/(2*Tp*1e6); ms_set=[0,pi/2,pi,3*pi/2];
ind=0; tempPhase=0; m_true_row=zeros(1,M);
for i=1:M
  if mod(i-1,N_meta)==0,ind=ind+1;tempPhase=ms_set(randsample(4,1));end
  m_true_row(i)=exp(1j*tempPhase);
end
sr=zeros(1,N); sr(N_delay+1:N_delay+M)=st_lfm.*m_true_row;
Gs=10^(SNR_dB/20);
sr=Gs*sr+(1/sqrt(2))*(randn(1,N)+1j*randn(1,N));
y=sr.'; x=st_lfm.'; true_m=m_true_row.';
fprintf('N=%d M=%d SNR=%ddB true_k=%d\n',N,M,SNR_dB,N_delay+1);
X_mat=diag(x); X1_mat=X_mat'*X_mat;
D1=eye(M); D1(1,:)=[]; D1(end+1,:)=0;
DD_m=(-eye(M)+D1)'*(-eye(M)+D1); alpha_TV=4;
L=N-M+1; Y_mat=zeros(M,L);
for k=1:L, Y_mat(:,k)=y(k:k+M-1); end
Ws=max(1,fix(M/50)); Je=zeros(1,L);
for k=1:L, z=Y_mat(:,k).*conj(x); Je(k)=sum(abs(movsum(z,Ws)).^2); end
[~,k0]=max(Je);
phi0=angle(sum((Y_mat(:,k0).*conj(x)).^4))/4;
sr0=(Y_mat(:,k0).*conj(x))*exp(-1j*phi0);
m_opt=sign(real(sr0))+1j*sign(imag(sr0));
current_k=k0;
fprintf('STCI k=%d true=%d err=%+d\n',k0,N_delay+1,k0-(N_delay+1));
MAX_ITER=10; BURNIN=2;
w=zeros(L,1); w(k0)=1;
whist=zeros(L,MAX_ITER); pc_hist=zeros(MAX_ITER,1);
for it=1:MAX_ITER
  fprintf('AM %d/%d  ',it,MAX_ITER);
  if it<=BURNIN, tv=x; else, tv=x.*m_opt; end
  vc=Y_mat'*tv;
  glo=max(1,current_k-2*M); ghi=min(L,current_k+2*M);
  gm=true(L,1); gm(glo:ghi)=false; vc(gm)=0;
  Lf=2*norm(vc)^2+1e-10; wt=w; zw=w; tf=1; lw=1e-5*norm(vc)^2;
  for j=1:80
    gf=-2*real(vc); ge=-2*lw*zw; eta=1/(Lf+2*lw+1e-10);
    wn=zw-eta*(gf+ge); wn=psimp(wn);
    tn=(1+sqrt(1+4*tf^2))/2; al=(tf-1)/tn;
    zw=wn+al*(wn-wt); wt=wn; tf=tn; lw=min(lw*1.5,8*norm(vc)^2);
  end
  w=wt; whist(:,it)=w;
  [~,current_k]=max(w); current_k=max(1,min(current_k,L));
  fprintf('k=%d err=%+d  ',current_k,current_k-(N_delay+1));
  y1=Y_mat(:,current_k); Xy1=X_mat'*y1;
  m1=m_opt; k_sc=(m1'*Xy1)/(real(m1'*X1_mat*m1)+1e-8);
  rs=linspace(-1,5,60);
  for kt=1:5
    Le=max(real(eig(abs(k_sc)^2*X1_mat+alpha_TV*DD_m)));
    for ii=1:60
      lm=rs(ii)*Le/2-1;
      bt=1/abs(max(real(eig(abs(k_sc)^2*X1_mat+alpha_TV*DD_m-lm*eye(M)))));
      gm2=abs(k_sc)^2*X1_mat*m1-conj(k_sc)*Xy1+alpha_TV*DD_m*m1-lm*m1;
      m1=m1-bt*gm2;
      m1=exp(1j*pi/4).*m1;
      m1=max(min(real(m1),sqrt(2)/2),-sqrt(2)/2)+1j*max(min(imag(m1),sqrt(2)/2),-sqrt(2)/2);
      m1=exp(-1j*pi/4).*m1;
    end
    k_sc=(m1'*Xy1)/(real(m1'*X1_mat*m1)+1e-8);
  end
  m_opt=m1;
  pc_hist(it)=abs((x.*m_opt)'*y1);
  fprintf('PC=%.3f\n',pc_hist(it));
  if it==MAX_ITER
    xv=abs(Y_mat'*(x.*m_opt)); [~,kx]=max(xv); kx=max(1,min(kx,L));
    if abs(kx-current_k)<=round(M/8)
      current_k=kx;
      fprintf('xcorr k=%d err=%+d\n',current_k,current_k-(N_delay+1));
    end
  end
end
m_hard=zeros(M,1);
[~,mi]=max([abs(real(m_opt)),abs(imag(m_opt))],[],2);
m_hard(mi==1)=sign(real(m_opt(mi==1)));
m_hard(mi==2)=1j*sign(imag(m_opt(mi==2)));
max_acc=0; best_m=m_hard;
for ps=[1,1j,-1,-1j]
  tm=m_hard*ps; ac=sum(abs(tm-true_m)<1e-3)/M*100;
  if ac>max_acc,max_acc=ac;best_m=tm;end
end
fprintf('\nTrue k=%d Est k=%d err=%+d acc=%.2f%%\n',...
  N_delay+1,current_k,current_k-(N_delay+1),max_acc);
y_ext=Y_mat(:,current_k); y_demod=y_ext.*conj(best_m);
pc_out=ifft(fft(y_demod,M).*conj(fft(x,M)));
[~,pc_idx]=max(abs(pc_out));
fprintf('PC peak at bin=%d\n',pc_idx);
figure('Position',[60 60 1100 720],'Name','V3 PC-Peak Fixed');
subplot(2,3,1); hold on; cm=lines(4);
for ii=1:min(4,MAX_ITER)
  ww=whist(:,ii); plot(ww/max(ww+1e-12),'Color',cm(ii,:),'LineWidth',1);
end
xline(N_delay+1,'r--'); xline(current_k,'g-');
title('w evolution'); xlabel('k'); grid on;
subplot(2,3,2); wf=whist(:,MAX_ITER); plot(wf,'LineWidth',1.5); hold on;
plot(current_k,wf(current_k),'r*','MarkerSize',10);
xline(N_delay+1,'b--'); title('final w'); grid on;
xlim([max(1,current_k-3*M),min(L,current_k+3*M)]);
subplot(2,3,3);
plot(1:M,mod(angle(true_m),2*pi),'b-','LineWidth',2.5); hold on;
plot(1:M,mod(angle(best_m),2*pi),'r--','LineWidth',1.8);
title(sprintf('acc=%.1f%%',max_acc)); xlabel('sym'); ylabel('phase');
yticks([0 pi/2 pi 3*pi/2]); yticklabels({'0','pi/2','pi','3pi/2'});
ylim([-0.3 2*pi+0.3]); grid on; legend('true','est');
subplot(2,3,4);
err_map=abs(best_m-true_m)>1e-3;
bar(1:M,double(err_map),'FaceColor',[0.85 0.2 0.2],'EdgeColor','none');
title(sprintf('errors %d/%d',sum(err_map),M)); grid on; ylim([0 1.3]);
subplot(2,3,5);
plot(1:MAX_ITER,pc_hist,'bo-','LineWidth',1.5,'MarkerSize',6);
title('PC score vs AM iter'); xlabel('iter'); ylabel('|PC|'); grid on;
subplot(2,3,6); plot(abs(pc_out),'LineWidth',1.5); xline(1,'r--');
title(sprintf('PC output peak@bin%d',pc_idx));
xlabel('delay bin'); ylabel('|PC|'); grid on;
sgtitle(sprintf('V3 SNR=%ddB acc=%.1f%% err=%+d',...
  SNR_dB,max_acc,current_k-(N_delay+1)),'FontSize',12,'FontWeight','bold');
function xp=psimp(v)
v=v(:);u=sort(v,'descend');cssv=cumsum(u);n=numel(v);
rho=find(u>(cssv-1)./(1:n)',1,'last');
thet=(cssv(rho)-1)/rho;xp=max(v-thet,0);
end
