%% Example of Section XII (Problem 2): complete outages with a sensitivity bound -- reproduction script
%
% Terminology of this script and of Fig. 7: "healthy" = nominal loop (theta = 0); "left/right actuator jammed" =
% complete loss of the left/right channel (theta = -1, 1); "bandwidth" = bound on the closed-loop pole magnitudes;
% "limit" for symmetric controllers = the infimum of Proposition 4, which is not attained.
%
% Plant with two identical actuators on the same scalar dynamics:
%       y = P * (etaL*uL + etaR*uR),   uL = -kL*y,   uR = -kR*y,
% etaL, etaR = 1 (healthy) or 0 (jammed). One fixed controller pair, no fault detection.
% Three closed loops: healthy, left actuator jammed, right actuator jammed.
% Measure: the largest of the three sensitivity peaks ||1/(1+L)||_inf.
%
% What the script shows for P = (s-1)/(s^2-2s+2):
%   1. a NON-SYMMETRIC stable controller pair (order 8, all closed-loop roots within 100 rad/s): worst peak 18.34
%   2. a SYMMETRIC controller (kL = kR) of the same order and bandwidth:                          worst peak 25.04
%   3. the exact limit for ALL symmetric controllers (any order, any bandwidth):                   20.667
%   4. the three sensitivity plots
%   5. an independent check with hinfstruct (Robust Control Toolbox; falls back to systune)
%
% Sections 1-4 need the Control System Toolbox only.
% B. Vanek, 11 Nov 2026. Controller coefficients are 7-digit decimals; with exactly these numbers the peaks
% 18.333 / 18.344 / 18.331 and the stability of all loops were verified in exact rational arithmetic.

clear; clc; close all
nP = [1 -1];  dP = [1 -2 2];            % P = nP/dP : poles 1+-j, right-half-plane zero at 1
z  = 1;       p  = 1 + 1i;
gstar = abs((z+p)*(z+conj(p))/((z-p)*(z-conj(p))));   % best sensitivity peak for P alone (no fault) = 5
fprintf('Plant alone: minimum achievable sensitivity peak gamma* = %.4f\n\n', gstar);

%% 1. Non-symmetric controller pair   kL = XL/Y,  kR = XR/Y
Y_ns  = [1 102.4935 402.5846 1238.492 2331.584 2453.184 2035.248 965.2827 424.5298];
XL_ns = [-90.95064 -223.4889 -644.0837 -619.1567 298.734 605.0348 748.8937 346.5723 173.4635];
XR_ns = [0.7485751 32.1817 206.1825 812.2167 2509.301 2784.65 2638.56 1275.236 629.2589];
fprintf('1. NON-SYMMETRIC pair (order %d)\n', numel(Y_ns)-1);
r_ns = three_loops(nP, dP, XL_ns, XR_ns, Y_ns);

%% 2. Symmetric controller of the same order and bandwidth   kL = kR = X/Y
Y_s = [1 191.0732 792.7143 2769.244 5609.062 5748.18 4195.622 1919.969 689.5714];
X_s = [-87.3815 -220.9144 -620.0832 -162.5536 3678.762 4326.691 3640.934 1699.58 662.0132];
fprintf('2. SYMMETRIC controller, same order and same bound on the closed-loop roots\n');
r_s = three_loops(nP, dP, X_s, X_s, Y_s);

%% 3. Exact limit for symmetric controllers of any order
% A jam halves the loop gain of a symmetric design, so the healthy loop must stay outside the disks
% |L+1| < 1/gamma and |L+2| < 2/gamma. For gamma > 3 these are disjoint and the admissible region is a ring;
% lifting to the strip that covers the ring gives a Pick-matrix test (one integer "sheet" k per complex pole).
% For this plant (one right-half-plane zero, one complex pole pair, gamma* = 5 <= 80) the symmetric infimum is
% determined by gamma* (Proposition 4(e)):
%       gamma* = 1/sin(pi*Delta/(2*L)),  cosh(L) = (gamma^2-5)/4,  tanh(Delta/2)^2 = (gamma^2-9)/(9*(gamma^2-1)).
price_inv = @(g) 1./sin(pi*2*atanh(sqrt((g.^2-9)./(9*(g.^2-1))))./(2*acosh((g.^2-5)/4)));
gsym = fzero(@(g) price_inv(g) - gstar, [3.001 500]);
fprintf('3. EXACT LIMIT for symmetric controllers: worst peak >= %.4f\n', gsym);
fprintf('   Pick test (min eigenvalue > 0 means some symmetric controller achieves that level; at the limit itself\n');
fprintf('   the matrix is singular and the infimum is not attained; values near zero are not resolved numerically):\n');
for g = [r_ns.worst, 20.0, gsym-0.01, gsym+0.01, 25]
    lam = max(arrayfun(@(k) sym_pick(g, z, p, k), -3:3));
    fprintf('      gamma = %8.4f :  best sheet gives %+.3e   -> %s\n', g, lam, ternary(lam > 1e-10, 'feasible', ternary(lam > -1e-10, 'unresolved (near the unattained limit)', 'NOT feasible')));
end
fprintf('\n   Summary: non-symmetric %.2f  <  symmetric limit %.2f  <  symmetric, same order %.2f\n', r_ns.worst, gsym, r_s.worst);
fprintf('            the non-symmetric pair is %.0f %% below the limit of ALL symmetric controllers,\n', 100*(1-r_ns.worst/gsym));
fprintf('            and %.0f %% below the symmetric design of the same order and bandwidth.\n\n', 100*(1-r_ns.worst/r_s.worst));

%% 4. Figure: the three sensitivities for both designs
w = logspace(-2, 3, 4000);
figure('Color','w','Position',[100 100 900 380]);
ttl = {sprintf('non-symmetric pair: worst peak %.2f', r_ns.worst), sprintf('symmetric controller: worst peak %.2f', r_s.worst)};
R = {r_ns, r_s};
for j = 1:2
    subplot(1,2,j); hold on; box on
    for i = 1:3, loglog(w, abs(squeeze(freqresp(R{j}.S{i}, w))), 'LineWidth', 1.3); end
    yline(gsym, 'k--', 'limit of all symmetric controllers', 'LabelHorizontalAlignment','left');
    set(gca,'XScale','log','YScale','log'); ylim([0.3 40]); grid on
    xlabel('frequency (rad/s)'); ylabel('|sensitivity|'); title(ttl{j});
    legend('healthy','left actuator jammed','right actuator jammed','Location','southwest');
end

%% 5. Independent check with hinfstruct (Robust Control Toolbox); systune is used if hinfstruct is not available
% Minimise the worst of the three sensitivity peaks over an order-8 controller with all closed-loop poles
% below 100 rad/s. Both are local methods: each run is warm-started from the design above and also uses
% random starts. In the symmetric case the result cannot go below the exact limit 20.667.
P_tf = tf(nP, dP);  nK = numel(Y_ns) - 1;  nStart = 3;
% non-symmetric: one two-output controller K = [kL; kR]
[A,B,C,D] = tf2ss([XL_ns; XR_ns], Y_ns);  K0 = balreal(ss(A,B,C,D));
K = tunableSS('K', nK, 2, 1);  K.A.Value = K0.A; K.B.Value = K0.B; K.C.Value = K0.C; K.D.Value = K0.D;
CLns = blkdiag(feedback(1, P_tf*[1 1]*K), feedback(1, P_tf*[0 1]*K), feedback(1, P_tf*[1 0]*K));
% symmetric: kL = kR = k
[A,B,C,D] = tf2ss(X_s, Y_s);  k0 = balreal(ss(A,B,C,D));
k = tunableSS('k', nK, 1, 1);  k.A.Value = k0.A; k.B.Value = k0.B; k.C.Value = k0.C; k.D.Value = k0.D;
CLs = blkdiag(feedback(1, 2*P_tf*k), feedback(1, P_tf*k));
try
    opt = hinfstructOptions('RandomStart', nStart, 'Display', 'off');
    if isprop(opt, 'MaxFrequency'), opt.MaxFrequency = 100; elseif isprop(opt, 'MaxRadius'), opt.MaxRadius = 100; end
    % sanity check of gamma*: the plant alone, unconstrained bandwidth, low order
    [~, g0] = hinfstruct(feedback(1, P_tf*tunableSS('c', 3, 1, 1)), hinfstructOptions('RandomStart', 2, 'Display', 'off'));
    [~, g_ns] = hinfstruct(CLns, opt);
    [~, g_s]  = hinfstruct(CLs, opt);
    fprintf('5. hinfstruct\n      plant alone (order-3 controller, no bandwidth limit): %.4f   (gamma* = %.4f)\n', g0, gstar);
    tool = 'hinfstruct';
catch err
    fprintf('5. hinfstruct not available (%s); using systune.\n', err.message);
    opt = systuneOptions('RandomStart', nStart, 'MaxRadius', 100, 'Display', 'off');
    CLns.InputName = {'d1','d2','d3'};  CLns.OutputName = {'e1','e2','e3'};
    CLs.InputName  = {'d1','d2'};       CLs.OutputName  = {'e1','e2'};
    [~, g_ns] = systune(CLns, TuningGoal.Gain(CLns.InputName, CLns.OutputName, 1), [], opt);
    [~, g_s]  = systune(CLs,  TuningGoal.Gain(CLs.InputName,  CLs.OutputName,  1), [], opt);
    tool = 'systune';
end
fprintf('      %s, order %d, closed-loop poles below 100 rad/s (warm start + %d random starts):\n', tool, nK, nStart);
fprintf('      non-symmetric  %.3f      symmetric  %.3f      (exact symmetric limit %.3f)\n', g_ns, g_s, gsym);

%% ------------------------------------------------------------------ local functions
function r = three_loops(nP, dP, XL, XR, Y)
% Closed-loop characteristic polynomials (controller realised once, with common denominator Y):
%   healthy       D  = dP*Y + nP*(XL+XR)
%   left jammed   NL = dP*Y + nP*XR        (only kR acts)
%   right jammed  NR = dP*Y + nP*XL        (only kL acts)
% Sensitivities: dP*Y/D, dP*Y/NL, dP*Y/NR.
    padd = @(a,b) [zeros(1,numel(b)-numel(a)) a] + [zeros(1,numel(a)-numel(b)) b];
    dY = conv(dP, Y);
    pol = {padd(dY, conv(nP, padd(XL, XR))), padd(dY, conv(nP, XR)), padd(dY, conv(nP, XL))};
    name = {'healthy', 'left actuator jammed', 'right actuator jammed'};
    r.S = cell(1,3); r.peak = zeros(1,3);
    for i = 1:3
        rt = roots(pol{i});
        r.S{i} = tf(dY, pol{i});
        r.peak(i) = getPeakGain(r.S{i}, 1e-7);
        fprintf('   %-22s stable: %d   max Re(root) = %8.4f   max |root| = %7.2f   sensitivity peak = %.4f\n', ...
                name{i}, all(real(rt) < 0), max(real(rt)), max(abs(rt)), r.peak(i));
    end
    r.worst = max(r.peak);
    fprintf('   controller poles stable: %d      WORST PEAK = %.4f\n\n', all(real(roots(Y)) < 0), r.worst);
end

function lam = sym_pick(gam, z, p, k)
% Pick matrix for symmetric controllers at level gam > 3, plant with one real RHP zero z and a pole pair p, conj(p).
% v = 1/(1+P*k) must map the right half-plane into {|v|<gam} minus {|v| >= gam*|2-v|}, v(z) = 1, v(p) = 0.
% The region is a ring; g = log(-phi(v/gam)) lifts it to the strip -L < Re g < 0; k is the sheet at the pole.
    al = 2/(gam+1); be = 2/(gam-1);
    t  = ((1+al*be) - sqrt((1+al*be)^2 - (al+be)^2))/(al+be);
    phi = @(w) (w - t)./(1 - t*w);
    L  = -log(phi(be));
    gz = log(-phi(1/gam)); gp = log(-phi(0));
    pts = [z; p; conj(p)];
    g   = [gz; gp + 2i*pi*k; gp - 2i*pi*k];
    G   = exp(1i*pi*(g + L/2)/L);               % strip -> right half-plane
    M   = (G + G')./(pts + pts');               % (G_i + conj(G_j))/(s_i + conj(s_j))
    lam = min(real(eig((M + M')/2)));
end

function s = ternary(c, a, b)
    if c, s = a; else, s = b; end
end
