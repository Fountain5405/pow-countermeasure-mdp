% sbs_rvi.m: the same #146 revenue model (sbs.mat, exported by sbs_export.py) solved with MDPtoolbox's
% mdp_relative_value_iteration, as the published selfish-mining MATLAB codes do (Sapirshtein et al.'s
% method: for a trial rho the reward is r - rho*d, and the attacker's share is the rho at which the
% optimal average reward is 0, found by bisection). An illegal action keeps its transition and gets a
% penalty of 1000, so it is never optimal. Run once per stopping tolerance epsilon (env EPS).
addpath(fullfile(getenv('HOME'), 'mdp_work/ref/MDPtoolbox'));
load(fullfile(getenv('SBS'), 'sbs.mat'));
eps_ = str2num(getenv('EPS'));
maxit = str2num(getenv('MAXIT'));
n = size(r, 1);
PEN = 1000;
lo = 0; hi = 1; t0 = tic; steps = 0;
while hi - lo > 1e-6
  rho = (lo + hi) / 2;
  R = r - rho * d - PEN * (1 - legal);
  [pol, avg, cpu] = mdp_relative_value_iteration(P, R, eps_, maxit);
  if avg > 0, lo = rho; else hi = rho; end
  steps = steps + 1;
  printf('STEP eps=%g rho=%.7f avg=%.3e cpu=%.1f\n', eps_, rho, avg, cpu); fflush(stdout);
end
pol = pol(:); ph = policy_howard(:);
same = mean(pol == ph);
illegal = sum(legal(sub2ind(size(legal), (1:n)', pol)) == 0);
printf('RESULT eps=%g share_lo=%.7f share_hi=%.7f g_howard=%.7f diff=%.2e steps=%d secs=%.0f same_action=%.4f illegal_actions=%d\n', ...
       eps_, lo, hi, g_howard, (lo + hi) / 2 - g_howard, steps, toc(t0), same, illegal);
fflush(stdout);
