function [W_seq,beta,mean_sigma2,shrinkage_gamma_seq,MSE_val,MSE_DL,b,c] = DL_training_AIFVB(X_train,y_train,X_validation,y_validation,n_units,batchsize,eps0)
% Inverse-free nat grad VB (weighted averaged version)
% Traing a neural network model with continuous reponse y.
% Bayesian Adaptive Group Lasso is used on the first-layer weights; no
% regularization is put on the rest. sigma2 and tau are updated by
% mean-field VB. Inverse gamma prior is used for sigma2
% INPUT
%   X_train, y_train:           training data (continuous response)
%   X_validation, y_validation: validation data
%   n_units:                    vector specifying the numbers of units in
%                               each layer
%   batchsize:                  mini-batch size used in each iteration
%   eps0:                       constant learning rate
% OUTPUT
%   W_seq:                      the optimal weights upto the last hidden
%                               layer
%   beta                        the optimal weights that connect last hidden layer to the output
%   mean_sigma2                 estimate of sigma2
%   shrinkage_gamma_seq         update of shrinkage parameters over
%                               iteration
%   MSE_DL                      mean squared error over iteration
% Written by: Minh-Ngoc Tran (minh-ngoc.tran@sydney.edu.au) 
% 
% =====================================================================%
data = [y_train,X_train];
datasize = length(y_train);

L = length(n_units); % the number of hidden layers
p = size(X_train,2)-1; % number of covariates
W_seq = cell(1,L); % cells to store weight matrices
index_track = zeros(1,L); % keep track of indices of Wj matrices: index_track(1) is the total elements in W1, index_track(2) is the total elements in W1 & W2,...
index_track(1) = n_units(1)*(p+1); % size of W1 is m1 x (p+1) with m1 number of units in the 1st hidden layer 
W1_tilde_index = n_units(1)+1:index_track(1); % index of W1 without biases, as the first column if W1 are biases
for j = 2:L
    index_track(j) = index_track(j-1)+n_units(j)*(n_units(j-1)+1);
end
d_w = index_track(L); % the total number of weights up to (and including) the last layer
d_beta = n_units(L)+1; % dimension of the weights beta connecting the last layer to the output
d_theta = d_w+d_beta; % the total number of parameters
%--------------------------------------
% initialise the weights
    layers = [size(X_train,2) n_units 1];
    weights = InitializeNN(layers);
    mu=[];
    for i=1:length(layers)-1
        mu=[mu;weights{i}(:)];
    end
%----------------------------------------
b = normrnd(0,0.01,d_theta,1); % initialise b and c
c = .01*ones(d_theta,1);
isotropic = false;
lambda=[mu;b;c];
lambda_bar = lambda; % weighted averaged estimate
mu_bar = mu; b_bar = b; c_bar = c;
d_lambda = length(lambda);

S = 200; % the number of Monte Carlo samples to estimate the gradient
tau = 10000; % threshold tau before reducing constant learning rate eps0
grad_weight = .6; %weight in the momentum 
norm_gradient_threshold = 100;
beta_IFVB = 1/4;
c_beta_IFVB = 0.001;
w_AIFVB = 2;
sum_AIFVB = 0;
outer_product = [];
iter = 1; % iteration

alpha0_sigma2 = 10; 
beta0_sigma2 = std(y_train)*(alpha0_sigma2-1); % hyperparameters for inverse-Gamma prior on sigma2

W1 = reshape(mu(1:index_track(1)),n_units(1),p+1);
W_seq{1} = W1; 
for j = 2:L
    index = index_track(j-1)+1:index_track(j);
    Wj = reshape(mu(index),n_units(j),n_units(j-1)+1);
    W_seq{j} = Wj; 
end
beta = mu(d_w+1:d_theta);
alpha_sigma2 = alpha0_sigma2+length(y_train)/2; % optimal VB parameter for updating sigma2 
beta_sigma2 = alpha_sigma2; % mean_sigma2 and mean_sigma2_inverse are initialised at small values 1/2 and 1 respectively  
mean_sigma2_inverse = alpha_sigma2/beta_sigma2;
mean_sigma2 = beta_sigma2/(alpha_sigma2-1);
[~,MSE_current] = prediction_loss(y_validation,X_validation,W_seq,beta,mean_sigma2) % compute prediction loss
MSE_DL(1) = MSE_current;

shrinkage_gamma = .01*ones(p,1); % initialise gamma_beta, the shrinkage parameters
mu_tau = zeros(p,1); lambda_tau = zeros(p,1); % parameters for the auxiliary tau_j
mu_matrixW1_tilde = reshape(mu(W1_tilde_index),n_units(1),p);
b_matrixW1_tilde = reshape(b(W1_tilde_index),n_units(1),p);
if isotropic
    for j = 1:p
        mean_column_j_tilde = mu_matrixW1_tilde(:,j)'*mu_matrixW1_tilde(:,j)+...
            b_matrixW1_tilde(:,j)'*b_matrixW1_tilde(:,j)+c^2*n_units(1);
        mu_tau(j) = shrinkage_gamma(j)/sqrt(mean_column_j_tilde);        
    end
    lambda_tau = shrinkage_gamma.^2;
else
    c_matrixW1_tilde = reshape(c(W1_tilde_index),n_units(1),p);
    for j = 1:p
        mean_column_j_tilde = mu_matrixW1_tilde(:,j)'*mu_matrixW1_tilde(:,j)+...
            b_matrixW1_tilde(:,j)'*b_matrixW1_tilde(:,j)+sum(c_matrixW1_tilde(:,j).^2);
        mu_tau(j) = shrinkage_gamma(j)/sqrt(mean_column_j_tilde);
    end
    lambda_tau = shrinkage_gamma.^2;
end
mean_inverse_tau = mu_tau; % VB mean <1/tau_j>
shrinkage_gamma_seq = shrinkage_gamma; %

minibatch = datasample(data,batchsize);
y = minibatch(:,1);
X = minibatch(:,2:end);

rqmc = normrnd(0,1,S,d_theta+1); % using MC random numbers
for s=1:S
    U_normal = rqmc(s,:)';
    epsilon1=U_normal(1);
    epsilon2=U_normal(2:end);
    theta=mu+epsilon1*b+c.*epsilon2;   

    W_seq = cell(1,L);        
    W1 = reshape(theta(1:index_track(1)),n_units(1),p+1);
    W_seq{1} = W1;
    for j = 2:L
        index = index_track(j-1)+1:index_track(j);
        Wj = reshape(theta(index),n_units(j),n_units(j-1)+1);
        W_seq{j} = Wj; 
    end
    beta = theta(d_w+1:d_theta);    
    
    W1_tilde = W1(:,2:end); % weights without biases
    W1_tilde_gamma = W1_tilde*diag(mean_inverse_tau);
    grad_prior_w_beta = [zeros(n_units(1),1);-W1_tilde_gamma(:);zeros(d_w+d_beta-index_track(1),1)];        
        
    grad_llh = gradient_log_likelihood(W_seq,beta,y,X,mean_sigma2_inverse,datasize);
     
    grad_h = grad_prior_w_beta+grad_llh; % gradient of log prior plus log-likelihood
    grad_log_q = grad_log_q_function(b,c,theta,mu,isotropic);
    grad_theta = grad_h-grad_log_q;    
    
    grad_g_lik_store(s,:) = [grad_theta;epsilon1*grad_theta;epsilon2.*grad_theta]';    
end
grad_lb = (mean(grad_g_lik_store))';

% update the outer products
    U_normal = normrnd(0,1,1,d_theta+1); 
    epsilon1=U_normal(1);
    epsilon2=U_normal(2:end)';
    theta_bar=mu_bar+b_bar*epsilon1+c_bar.*epsilon2;   
    grad_log_q_lambda = grad_log_q_lambda_function(b_bar,c_bar,theta_bar,mu_bar);
    outer_product_new = grad_log_q_lambda;
    scale = grad_log_q_lambda'*grad_log_q_lambda;
    for k = 1:size(outer_product,2)
        outer_product_new = outer_product_new - (outer_product(:,k)'*grad_log_q_lambda)*outer_product(:,k);
        scale = scale - (outer_product(:,k)'*grad_log_q_lambda)^2;
    end
    outer_product_new = 1/sqrt(1+scale)*outer_product_new;
    outer_product =[outer_product,outer_product_new];
    % now update outer_product with Gaussian noise, also compute natural gradient NatGradient
    NatGradient = grad_lb;
    z_IFVB = normrnd(0,1,d_lambda,1);
    outer_product_new = z_IFVB;
    scale = z_IFVB'*z_IFVB;
    for k = 1:size(outer_product,2)
        NatGradient = NatGradient - (outer_product(:,k)'*grad_lb)*outer_product(:,k);
        outer_product_new = outer_product_new - (outer_product(:,k)'*z_IFVB)*outer_product(:,k);
        scale = scale - (outer_product(:,k)'*z_IFVB)^2;
    end
    scale = c_beta_IFVB/(iter+1)^beta_IFVB/(1+c_beta_IFVB/(iter+1)^beta_IFVB*scale);
    outer_product_new = sqrt(scale)*outer_product_new;
    outer_product =[outer_product,outer_product_new];

    NatGradient = iter*NatGradient;   
    grad_norm = norm(NatGradient);
    if norm(NatGradient)>norm_gradient_threshold
        NatGradient = (norm_gradient_threshold/grad_norm)*NatGradient; % gradient clipping
    end

gradient_bar = NatGradient; % using gradient momentum
max_iter=100000;
iter=1;
stop=false;
patience_parameter = 20; % stop if test error not improved after patience_parameter iterations
lambda_best = lambda; 
patience = 0;

while ~stop 
    iter = iter+1

    minibatch = datasample(data,batchsize);
    y = minibatch(:,1);
    X = minibatch(:,2:end);
    rqmc = normrnd(0,1,S,d_theta+1); % using MC random numbers
    for s=1:S
        U_normal = rqmc(s,:)';
        epsilon1=U_normal(1);
        epsilon2=U_normal(2:end);
        theta=mu+b*epsilon1+c.*epsilon2;   

        W_seq = cell(1,L);        
        W1 = reshape(theta(1:index_track(1)),n_units(1),p+1);
        W_seq{1} = W1;
        for j = 2:L
            index = index_track(j-1)+1:index_track(j);
            Wj = reshape(theta(index),n_units(j),n_units(j-1)+1);
            W_seq{j} = Wj; 
        end
        beta = theta(d_w+1:d_w+d_beta);    

        W1_tilde = W1(:,2:end); % weights without biases
        W1_tilde_gamma = W1_tilde*diag(mean_inverse_tau);
        grad_prior_w_beta = [zeros(n_units(1),1);-W1_tilde_gamma(:);zeros(d_w+d_beta-index_track(1),1)];        

        grad_llh = gradient_log_likelihood(W_seq,beta,y,X,mean_sigma2_inverse,datasize);

        grad_h = grad_prior_w_beta+grad_llh;
        grad_log_q = grad_log_q_function(b,c,theta,mu,isotropic);
        grad_theta = grad_h-grad_log_q;
    
        grad_g_lik_store(s,:) = [grad_theta;epsilon1*grad_theta;epsilon2.*grad_theta]';
    end
    grad_lb = (mean(grad_g_lik_store))';

    % now, update the outer products
    U_normal = normrnd(0,1,1,d_theta+1); 
    epsilon1=U_normal(1);
    epsilon2=U_normal(2:end)';
    theta_bar=mu_bar+b_bar*epsilon1+c_bar.*epsilon2;   
    grad_log_q_lambda = grad_log_q_lambda_function(b_bar,c_bar,theta_bar,mu_bar);
    outer_product_new = grad_log_q_lambda;
    scale = grad_log_q_lambda'*grad_log_q_lambda;
    for k = 1:size(outer_product,2)
        outer_product_new = outer_product_new - (outer_product(:,k)'*grad_log_q_lambda)*outer_product(:,k);
        scale = scale - (outer_product(:,k)'*grad_log_q_lambda)^2;
    end
    outer_product_new = 1/sqrt(1+scale)*outer_product_new;
    outer_product =[outer_product,outer_product_new];
    % now update outer_product with Gaussian noise, also compute natural gradient NatGradient
    NatGradient = grad_lb;
    z_IFVB = normrnd(0,1,d_lambda,1);
    outer_product_new = z_IFVB;
    scale = z_IFVB'*z_IFVB;
    for k = 1:size(outer_product,2)
        NatGradient = NatGradient - (outer_product(:,k)'*grad_lb)*outer_product(:,k);
        outer_product_new = outer_product_new - (outer_product(:,k)'*z_IFVB)*outer_product(:,k);
        scale = scale - (outer_product(:,k)'*z_IFVB)^2;
    end
    scale = c_beta_IFVB/(iter+1)^beta_IFVB/(1+c_beta_IFVB/(iter+1)^beta_IFVB*scale);
    outer_product_new = sqrt(scale)*outer_product_new;
    outer_product =[outer_product,outer_product_new];
    if size(outer_product,2)>100
        outer_product = outer_product(:,end-99:end); % keep the last 100 outer_products
    end
    
    NatGradient = iter*NatGradient;
    grad_norm = norm(NatGradient);
    if norm(NatGradient)>norm_gradient_threshold
        NatGradient = (norm_gradient_threshold/grad_norm)*NatGradient;
    end
    
    gradient_bar = grad_weight*gradient_bar+(1-grad_weight)*NatGradient; % gradient momentum    

    
    if iter>tau
        stepsize=eps0*tau/iter;
    else
        stepsize=eps0;
    end
    
    lambda=lambda+stepsize*gradient_bar;

    % updated weighted averaged estimate
    sum_AIFVB = sum_AIFVB + (log(iter+1))^w_AIFVB;
    lambda_bar = lambda_bar + (log(iter+1))^w_AIFVB/sum_AIFVB*(lambda-lambda_bar);
    
    mu=lambda(1:d_theta,1);
    b=lambda(d_theta+1:2*d_theta,1);
    c=lambda(2*d_theta+1:end);
    mu_bar=lambda_bar(1:d_theta,1);
    b_bar=lambda_bar(d_theta+1:2*d_theta,1);
    c_bar=lambda_bar(2*d_theta+1:end);

    W1 = reshape(mu_bar(1:index_track(1)),n_units(1),p+1);
    W_seq{1} = W1; 
    for j = 2:L
        index = index_track(j-1)+1:index_track(j);
        Wj = reshape(mu_bar(index),n_units(j),n_units(j-1)+1);
        W_seq{j} = Wj; 
    end
    beta = mu_bar(d_w+1:d_theta);

% update tau and shrinkage parameters    
    if mod(iter,1) == 0
        mu_matrixW1_tilde = reshape(mu_bar(W1_tilde_index),n_units(1),p);
        b_matrixW1_tilde = reshape(b_bar(W1_tilde_index),n_units(1),p);
        if isotropic
            for j = 1:p
                mean_column_j_tilde = mu_matrixW1_tilde(:,j)'*mu_matrixW1_tilde(:,j)+...
                    b_matrixW1_tilde(:,j)'*b_matrixW1_tilde(:,j)+c_bar^2*n_units(1);
                mu_tau(j) = shrinkage_gamma(j)/sqrt(mean_column_j_tilde);
                lambda_tau(j) = shrinkage_gamma(j)^2;
            end
        else
            c_matrixW1_tilde = reshape(c_bar(W1_tilde_index),n_units(1),p);
            for j = 1:p
                mean_column_j_tilde = mu_matrixW1_tilde(:,j)'*mu_matrixW1_tilde(:,j)+...
                    b_matrixW1_tilde(:,j)'*b_matrixW1_tilde(:,j)+sum(c_matrixW1_tilde(:,j).^2);
                mu_tau(j) = shrinkage_gamma(j)/sqrt(mean_column_j_tilde);
                lambda_tau(j) = shrinkage_gamma(j)^2;
            end
        end
        mean_inverse_tau = mu_tau;
        mean_tau = 1./mu_tau+1./lambda_tau;
        shrinkage_gamma = sqrt((n_units(1)+1)./mean_tau);
        shrinkage_gamma_seq = [shrinkage_gamma_seq,shrinkage_gamma];
    end
      
% update VB posterior for sigma2, which is inverse Gamma    
    if (iter >= 10)&&(mod(iter,1) == 0)     
        beta_sigma2 = beta0_sigma2+sum_residual_squared(y_train,X_train,W_seq,beta)/2;
        mean_sigma2_inverse = alpha_sigma2/beta_sigma2;
        mean_sigma2 = beta_sigma2/(alpha_sigma2-1);
    end

    [~,MSE_current] = prediction_loss(y_validation,X_validation,W_seq,beta,mean_sigma2);
    MSE_current
    MSE_DL(iter) = MSE_current;
   
    if MSE_DL(iter)<=min(MSE_DL)
        lambda_best = lambda;
        lambda_bar_best = lambda_bar;
        patience = 0;
    else
        patience = patience+1;
    end
    
    if (patience>patience_parameter)||(iter>max_iter) stop = true; end 
end

%lambda = lambda_best;
lambda = lambda_bar_best;
mu=lambda(1:d_theta,1);
b=lambda(d_theta+1:2*d_theta,1);
c=lambda(2*d_theta+1:end);

W1 = reshape(mu(1:index_track(1)),n_units(1),p+1);
W_seq{1} = W1; 
for j = 2:L
    index = index_track(j-1)+1:index_track(j);
    Wj = reshape(mu(index),n_units(j),n_units(j-1)+1);
    W_seq{j} = Wj; 
end
beta = mu(d_w+1:d_w+d_beta);
[~,MSE_val] = prediction_loss(y_validation,X_validation,W_seq,beta,mean_sigma2);
end