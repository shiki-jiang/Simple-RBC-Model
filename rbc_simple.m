%% rbc_simple.m
% Simple RBC model with inelastic labor solved by value function iteration.
% The script produces three objects:
% 1) a simulated time series under repeated random TFP shocks,
% 2) the capital policy function k' = g(k,z),
% 3) impulse responses to a one-time positive productivity shock.

clear; clc; close all;
rng(1);

%% 1) Parameters
beta   = 0.96;   % discount factor
alpha  = 0.36;   % capital share
delta  = 0.08;   % depreciation rate
rho    = 0.90;   % persistence of log productivity
sigmae = 0.02;   % std. dev. of innovation in log productivity

%% 2) Grids
Nz = 7;          % number of TFP states
Nk = 300;        % number of capital grid points

% Deterministic steady state at mean productivity A = 1
kss = ((alpha * beta) / (1 - beta * (1 - delta)))^(1 / (1 - alpha));
css = kss^alpha - delta * kss;
iss = delta * kss;
yss = kss^alpha;

kmin = 0.5 * kss;
kmax = 1.5 * kss;
kgrid = linspace(kmin, kmax, Nk)';

% z is log productivity, so A = exp(z)
[zgrid, P] = tauchen(Nz, 0, rho, sigmae, 3);
[~, iz0] = min(abs(zgrid));

fprintf('Steady state: k = %.4f, c = %.4f, y = %.4f, i = %.4f\n', kss, css, yss, iss);

%% 3) Value Function Iteration
% Bellman equation:
% V(k,z) = max_{k'} { log(c) + beta * E[V(k',z') | z] }
% where c = exp(z) * k^alpha + (1-delta)k - k'
%
% Economic meaning:
% - For each current state (k,z), the household compares every possible k'.
% - A higher k' means more saving today and lower consumption today.
% - But a higher k' also gives more capital tomorrow, which raises future value.
% - VFI keeps updating this tradeoff until the value function stops moving.

V        = zeros(Nk, Nz);
Vnew     = V;
polK_idx = ones(Nk, Nz);

maxit = 1000;
tol   = 1e-6;

for it = 1:maxit
    % EV(:,iz) stores E[V(k',z') | current z = zgrid(iz)] for every choice of k'.
    % Rows correspond to the choice k', columns correspond to today's z.
    % This is the continuation value that gets added to current utility.
    EV = V * P';

    for iz = 1:Nz
        A = exp(zgrid(iz));

        for ik = 1:Nk
            k = kgrid(ik);

            % Resources available before choosing next period capital.
            resource = A * k^alpha + (1 - delta) * k;

            % Try every grid point as a candidate choice for k'.
            kp_candidates = kgrid;
            c_candidates = resource - kp_candidates;

            % Infeasible choices get a very negative payoff.
            value_candidates = -1e12 * ones(Nk, 1);
            feasible = c_candidates > 0;
            value_candidates(feasible) = log(c_candidates(feasible)) + beta * EV(feasible, iz);

            % Pick the k' that gives the highest value.
            [Vnew(ik, iz), best_idx] = max(value_candidates);
            polK_idx(ik, iz) = best_idx;
        end
    end

    err = max(abs(Vnew(:) - V(:)));
    V = Vnew;

    if mod(it, 50) == 0 || it == 1
        fprintf('VFI iter %d, sup norm = %.3e\n', it, err);
    end
    if err < tol
        fprintf('VFI converged in %d iterations.\n', it);
        break;
    end
end

if it == maxit
    warning('VFI hit the maximum number of iterations before meeting tolerance.');
end

polK = kgrid(polK_idx);

%% 4) Simulate a long sample path with repeated random shocks
% This is not an IRF. Here the economy is hit by a new random TFP shock each period.
% The plots show the model-generated time series that result from the policy rule.
T = 2000;
burn = 200;

k_sim = zeros(T, 1);
z_sim = zeros(T, 1);
y_sim = zeros(T, 1);
c_sim = zeros(T, 1);
i_sim = zeros(T, 1);

k_sim(1) = kss;
z_idx = iz0;
z_sim(1) = zgrid(z_idx);

for t = 1:T-1
    k_now = k_sim(t);
    z_now = zgrid(z_idx);
    A_now = exp(z_now);

    [~, ik] = min(abs(kgrid - k_now));
    kp = polK(ik, z_idx);

    y_now = A_now * k_now^alpha;
    c_now = y_now + (1 - delta) * k_now - kp;
    i_now = kp - (1 - delta) * k_now;

    y_sim(t) = y_now;
    c_sim(t) = c_now;
    i_sim(t) = i_now;
    k_sim(t + 1) = kp;

    % Draw tomorrow's productivity state from the Markov chain.
    u = rand;
    cdf = cumsum(P(z_idx, :));
    z_idx = find(u <= cdf, 1, 'first');
    z_sim(t + 1) = zgrid(z_idx);
end

% Fill the final-period observables to avoid the fake drop to zero at T.
y_sim(T) = exp(z_sim(T)) * k_sim(T)^alpha;
[~, ikT] = min(abs(kgrid - k_sim(T)));
kpT = polK(ikT, find_closest_index(zgrid, z_sim(T)));
c_sim(T) = y_sim(T) + (1 - delta) * k_sim(T) - kpT;
i_sim(T) = kpT - (1 - delta) * k_sim(T);

idx = (burn + 1):T;
Y = y_sim(idx);
C = c_sim(idx);
I = i_sim(idx);
K = k_sim(idx);
A = exp(z_sim(idx));

fprintf('\nSimulated moments after burn-in:\n');
fprintf('mean(Y)=%.4f, std(Y)=%.4f\n', mean(Y), std(Y));
fprintf('mean(C)=%.4f, std(C)=%.4f\n', mean(C), std(C));
fprintf('mean(I)=%.4f, std(I)=%.4f\n', mean(I), std(I));
fprintf('mean(K)=%.4f, std(K)=%.4f\n', mean(K), std(K));

%% 5) IRF from the policy function
% This mimics the Dynare IRF idea:
% - start at steady state,
% - apply one positive TFP shock at t=1,
% - then let productivity decay with no further shocks.
H = 20;

z_irf = zeros(H, 1);
k_irf = zeros(H, 1);
y_irf = zeros(H, 1);
c_irf = zeros(H, 1);
i_irf = zeros(H, 1);

z_irf(1) = sigmae;   % one-standard-deviation innovation to log productivity
k_irf(1) = kss;

for t = 1:H
    if t > 1
        z_irf(t) = rho * z_irf(t - 1);
    end

    k_now = k_irf(t);
    z_now = z_irf(t);
    A_now = exp(z_now);

    kp = interp2(zgrid, kgrid, polK, z_now, k_now, 'linear');

    % If interpolation evaluates slightly outside the grid, fall back to nearest point.
    if isnan(kp)
        kp = polK(find_closest_index(kgrid, k_now), find_closest_index(zgrid, z_now));
    end

    y_irf(t) = A_now * k_now^alpha;
    c_irf(t) = y_irf(t) + (1 - delta) * k_now - kp;
    i_irf(t) = kp - (1 - delta) * k_now;

    if t < H
        k_irf(t + 1) = kp;
    end
end

% Report IRFs as deviations from steady state.
y_dev = y_irf - yss;
c_dev = c_irf - css;
i_dev = i_irf - iss;
k_dev = k_irf - kss;

%% 6) Plots
figure;
subplot(3,2,1); plot(Y, 'LineWidth', 1.0); title('Output Time Series');
subplot(3,2,2); plot(C, 'LineWidth', 1.0); title('Consumption Time Series');
subplot(3,2,3); plot(I, 'LineWidth', 1.0); title('Investment Time Series');
subplot(3,2,4); plot(K, 'LineWidth', 1.0); title('Capital Time Series');
subplot(3,2,5); plot(A, 'LineWidth', 1.0); title('TFP Time Series');

figure;
plot(kgrid, polK(:, iz0), 'LineWidth', 1.5); hold on;
plot(kgrid, kgrid, '--k');
title('Capital Policy Function at Mean Productivity');
xlabel('Current capital k_t');
ylabel('Next-period capital k_{t+1}');
legend('Policy', '45-degree line', 'Location', 'best');

figure;
subplot(3,2,1); plot(1:H, y_dev, 'k', 'LineWidth', 1.5); title('IRF: Output');
subplot(3,2,2); plot(1:H, c_dev, 'k', 'LineWidth', 1.5); title('IRF: Consumption');
subplot(3,2,3); plot(1:H, i_dev, 'k', 'LineWidth', 1.5); title('IRF: Investment');
subplot(3,2,4); plot(1:H, k_dev, 'k', 'LineWidth', 1.5); title('IRF: Capital');
subplot(3,2,5); plot(1:H, z_irf, 'k', 'LineWidth', 1.5); title('IRF: log Productivity');

%% ---------- Local functions ----------
function [z, P] = tauchen(N, mu, rho, sigmae, m)
    % Discretize z_{t+1} = mu + rho(z_t - mu) + eps_{t+1}, eps ~ N(0,sigmae^2)
    sigma_z = sigmae / sqrt(1 - rho^2);
    zmax = mu + m * sigma_z;
    zmin = mu - m * sigma_z;
    z = linspace(zmin, zmax, N)';
    step = (zmax - zmin) / (N - 1);

    P = zeros(N, N);
    for i = 1:N
        for j = 1:N
            if j == 1
                x = (z(1) - mu - rho * (z(i) - mu) + step / 2) / sigmae;
                P(i, j) = normcdf_local(x);
            elseif j == N
                x = (z(N) - mu - rho * (z(i) - mu) - step / 2) / sigmae;
                P(i, j) = 1 - normcdf_local(x);
            else
                ub = (z(j) - mu - rho * (z(i) - mu) + step / 2) / sigmae;
                lb = (z(j) - mu - rho * (z(i) - mu) - step / 2) / sigmae;
                P(i, j) = normcdf_local(ub) - normcdf_local(lb);
            end
        end
    end
end

function p = normcdf_local(x)
    p = 0.5 * erfc(-x / sqrt(2));
end

function idx = find_closest_index(grid, x)
    [~, idx] = min(abs(grid - x));
end
