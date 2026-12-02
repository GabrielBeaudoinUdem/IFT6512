# ==============================================================================
# Script 02: Constructeur JuMP / HiGHS de la Forme Extensive (Two-Stage SMILP + CVaR)
# Projet IFT 6512 - Programmation stochastique (Automne 2026)
# Étudiant : Gabriel Beaudoin
# ==============================================================================

module ModelSMILP

export solve_extensive_smilp, calculate_cvar_expost,
       solve_subproblem_benders, solve_lshaped

using JuMP
using HiGHS
using Statistics
using ..Config: holding_penalty, DELTA_HOLD_RATE

"""
    calculate_cvar_expost(psi_vals::Vector{Float64}, prob::Vector{Float64}, beta::Float64)

Calcule ex-post la VaR_beta et la CVaR_beta de la distribution des pertes X_s = -Psi_s.
"""
function calculate_cvar_expost(psi_vals::Vector{Float64}, prob::Vector{Float64}, beta::Float64)
    S = length(psi_vals)
    losses = -psi_vals
    # Tri des pertes
    perm = sortperm(losses)
    sorted_losses = losses[perm]
    sorted_prob   = prob[perm]
    
    # Calcul de la VaR_beta (plus petit niveau tel que P(X <= VaR) >= beta)
    cum_p = 0.0
    var_idx = S
    for i in 1:S
        cum_p += sorted_prob[i]
        if cum_p >= beta - 1e-9
            var_idx = i
            break
        end
    end
    var_val = sorted_losses[var_idx]
    
    # Formule de Rockafellar-Uryasev pour CVaR exacte:
    # CVaR = var_val + 1/(1-beta) * sum( p_s * max(0, loss_s - var_val) )
    shortfalls = [max(0.0, l - var_val) for l in sorted_losses]
    cvar_val = var_val + (1.0 / (1.0 - beta)) * sum(sorted_prob .* shortfalls)
    
    return (var = var_val, cvar = cvar_val)
end

"""
    solve_extensive_smilp(...)

Construit et résout la forme extensive du Two-Stage SMILP sous JuMP + HiGHS.
"""
function solve_extensive_smilp(
    c_buy::Vector{Int},
    I0::Vector{Int},
    L::Vector{Int},
    kappa::Vector{Float64},
    r_high::AbstractMatrix{<:Real}, # M x S
    r_low::AbstractMatrix{<:Real},  # M x S
    V_high::AbstractMatrix{<:Real}, # M x S
    V_low::AbstractMatrix{<:Real},  # M x S
    prob::Vector{Float64};
    B::Int = 10_000_000,
    K::Int = 3,
    m_cycles::Int = 1,
    gamma::Float64 = 0.70,
    q_short::Float64 = 0.05,
    delta_hold_rate::Float64 = 0.03,
    beta::Float64 = 0.95,
    lambda::Float64 = 0.0,
    integer_second_stage::Bool = false,
    fixed_first_stage::Union{Nothing, Tuple{Vector{Int}, Vector{Int}}} = nothing,
    q_hold_scen::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    silent::Bool = true
)
    M, S = size(r_high)
    @assert length(c_buy) == M "Dimensions incompatibles pour c_buy"
    @assert length(I0) == M "Dimensions incompatibles pour I0"
    @assert length(L) == M "Dimensions incompatibles pour L"
    @assert length(kappa) == M "Dimensions incompatibles pour kappa"
    @assert length(prob) == S "Dimensions incompatibles pour prob"
    @assert isapprox(sum(prob), 1.0; atol=1e-5) "Les probabilités doivent sommer à 1.0"
    @assert 0.0 <= lambda < 1.0 "Le paramètre lambda doit appartenir à [0, 1[ pour garantir la stricte incitation du profit espéré hors de la queue de perte"
    
    # 1. Précalculs des paramètres dérivés
    # Capacités d'absorption par scénario U_i^{s,high} et U_i^{s,low}
    U_high = [floor(Int, kappa[i] * V_high[i, s]) for i in 1:M, s in 1:S]
    U_low  = [floor(Int, kappa[i] * V_low[i, s])  for i in 1:M, s in 1:S]
    
    # Valeur de conservation en banque : q_i^hold = c_i^buy - delta_i (ou matrice scénarielle ex-post si fournie)
    q_hold = [c_buy[i] - holding_penalty(c_buy[i]; delta_rate = delta_hold_rate) for i in 1:M]
    q_hold_eff = q_hold_scen === nothing ? repeat(Float64.(q_hold), 1, S) : Float64.(q_hold_scen)
    
    # 2. Initialisation du modèle JuMP
    model = Model(HiGHS.Optimizer)
    set_attribute(model, "threads", 1)
    if silent
        set_silent(model)
    end
    
    # 3. Variables de Premier Étage
    if fixed_first_stage === nothing
        @variable(model, z[1:M], Bin)
        @variable(model, x[1:M] >= 0, Int)
    else
        fixed_z, fixed_x = fixed_first_stage
        @variable(model, z[1:M])
        @variable(model, x[1:M] >= 0)
        for i in 1:M
            fix(z[i], Float64(fixed_z[i]); force=true)
            fix(x[i], Float64(fixed_x[i]); force=true)
        end
    end
    
    # Contraintes de Premier Étage
    @constraint(model, con_cardinality, sum(z[i] for i in 1:M) <= K)
    @constraint(model, con_budget, sum(c_buy[i] * x[i] for i in 1:M) <= B)
    @constraint(model, con_quota[i=1:M], x[i] <= (m_cycles * L[i]) * z[i])
    
    # 4. Variables de Second Étage (pour chaque scénario s)
    if integer_second_stage
        @variable(model, y_high[1:M, 1:S] >= 0, Int)
        @variable(model, y_low[1:M, 1:S]  >= 0, Int)
        @variable(model, w[1:M, 1:S]      >= 0, Int)
    else
        @variable(model, y_high[1:M, 1:S] >= 0)
        @variable(model, y_low[1:M, 1:S]  >= 0)
        @variable(model, w[1:M, 1:S]      >= 0)
    end
    @variable(model, v[1:S]           >= 0)
    
    # Contraintes de Second Étage
    @constraint(model, con_balance[i=1:M, s=1:S],
        y_high[i, s] + y_low[i, s] + w[i, s] == I0[i] + x[i]
    )
    @constraint(model, con_cap_high[i=1:M, s=1:S],
        y_high[i, s] <= U_high[i, s] * z[i]
    )
    @constraint(model, con_cap_low[i=1:M, s=1:S],
        y_low[i, s]  <= U_low[i, s]  * z[i]
    )
    @constraint(model, con_cash_recovery[s=1:S],
        sum(r_high[i, s] * y_high[i, s] + r_low[i, s] * y_low[i, s] for i in 1:M) + v[s] >=
        gamma * sum(c_buy[i] * x[i] for i in 1:M)
    )
    
    # Profit opérationnel par scénario Psi_s
    @expression(model, psi[s=1:S],
        - sum(c_buy[i] * (I0[i] + x[i]) for i in 1:M) +
        sum(r_high[i, s] * y_high[i, s] + r_low[i, s] * y_low[i, s] + q_hold_eff[i, s] * w[i, s] for i in 1:M) -
        q_short * v[s]
    )
    
    # 5. Définition de l'Objectif
    if lambda == 0.0
        # Cas 1 : Neutre au risque (Maximisation de l'espérance pure)
        @objective(model, Max, sum(prob[s] * psi[s] for s in 1:S))
    else
        # Cas 2 : Averse au risque (Espérance - lambda * CVaR)
        @variable(model, zeta)
        @variable(model, u[1:S] >= 0)
        @constraint(model, con_cvar[s=1:S], u[s] + psi[s] + zeta >= 0)
        @objective(model, Max,
            (1.0 - lambda) * sum(prob[s] * psi[s] for s in 1:S) -
            lambda * (zeta + (1.0 / (1.0 - beta)) * sum(prob[s] * u[s] for s in 1:S))
        )
    end
    
    # 6. Résolution
    t_start = time()
    optimize!(model)
    solve_time = time() - t_start
    
    status = termination_status(model)
    @assert status in [MOI.OPTIMAL, MOI.LOCALLY_SOLVED] "Résolution SMILP échouée avec statut : $status"
    
    # 7. Extraction des résultats
    z_sol = [round(Int, value(z[i])) for i in 1:M]
    x_sol = [round(Int, value(x[i])) for i in 1:M]
    psi_sol = [Float64(value(psi[s])) for s in 1:S]
    E_psi = sum(prob[s] * psi_sol[s] for s in 1:S)
    obj_val = objective_value(model)
    
    # 7b. Calcul exact de VaR et CVaR (robuste aux plateaux de quantiles discrets)
    cvar_metrics = calculate_cvar_expost(psi_sol, prob, beta)
    var_sol  = cvar_metrics.var
    cvar_sol = cvar_metrics.cvar
    if lambda > 0.0
        cvar_lin = value(zeta) + (1.0 / (1.0 - beta)) * sum(prob[s] * value(u[s]) for s in 1:S)
        @assert isapprox(cvar_sol, cvar_lin; rtol=1e-4, atol=1e-2) "Écart entre CVaR linéarisée et CVaR ex-post"
    end
    
    return (
        obj_val = obj_val,
        z = z_sol,
        x = x_sol,
        E_psi = E_psi,
        psi_vals = psi_sol,
        var_beta = var_sol,
        cvar_beta = cvar_sol,
        solve_time = solve_time,
        model = model
    )
end

"""
    solve_subproblem_benders(...)

Résout le sous-problème LP de second étage pour un scénario s et un candidat (x_hat, z_hat).
Vérifie numériquement la dualité forte LP et retourne (psi_star, pi_s, mu_s).
"""
function solve_subproblem_benders(
    s::Int, x_hat::Vector{Float64}, z_hat::Vector{Float64},
    c_buy::Vector{Int}, I0::Vector{Int}, q_hold::Vector{<:Real},
    r_high_s::AbstractVector{<:Real}, r_low_s::AbstractVector{<:Real},
    U_high_s::AbstractVector{<:Real}, U_low_s::AbstractVector{<:Real},
    gamma::Float64, q_short::Float64
)
    M = length(c_buy)
    sub = Model(HiGHS.Optimizer)
    set_silent(sub)
    set_attribute(sub, "threads", 1)

    @variable(sub, y_high[1:M] >= 0)
    @variable(sub, y_low[1:M]  >= 0)
    @variable(sub, w[1:M]      >= 0)
    @variable(sub, v           >= 0)

    @constraint(sub, con_inv[i=1:M],  y_high[i] + y_low[i] + w[i] == I0[i] + x_hat[i])
    @constraint(sub, con_high[i=1:M], y_high[i] <= U_high_s[i] * z_hat[i])
    @constraint(sub, con_low[i=1:M],  y_low[i]  <= U_low_s[i]  * z_hat[i])
    @constraint(sub, con_cash,
        sum(r_high_s[i] * y_high[i] + r_low_s[i] * y_low[i] for i in 1:M) + v >=
        gamma * sum(c_buy[i] * x_hat[i] for i in 1:M)
    )

    const_cost = -sum(c_buy[i] * (I0[i] + x_hat[i]) for i in 1:M)
    @objective(sub, Max,
        const_cost +
        sum(r_high_s[i] * y_high[i] + r_low_s[i] * y_low[i] + q_hold[i] * w[i] for i in 1:M) -
        q_short * v
    )

    optimize!(sub)
    @assert termination_status(sub) in [MOI.OPTIMAL, MOI.LOCALLY_SOLVED] "Sous-problème $s non optimal"

    psi_star = objective_value(sub)

    alpha_inv = [shadow_price(con_inv[i])  for i in 1:M]
    nu_high   = [shadow_price(con_high[i]) for i in 1:M]
    nu_low    = [shadow_price(con_low[i])  for i in 1:M]
    beta_cash = -shadow_price(con_cash)
    @assert beta_cash <= 1e-6 "Le multiplicateur dual de trésorerie beta_cash doit être non-positif (<= 0)"

    dual_obj = const_cost +
               sum((I0[i] + x_hat[i]) * alpha_inv[i] for i in 1:M) +
               sum(z_hat[i] * (U_high_s[i] * nu_high[i] + U_low_s[i] * nu_low[i]) for i in 1:M) +
               (gamma * sum(c_buy[i] * x_hat[i] for i in 1:M)) * beta_cash

    @assert isapprox(psi_star, dual_obj; rtol=1e-4, atol=1e-2) "Erreur dualité LP au scénario $s: primal=$(psi_star), dual=$(dual_obj)"

    pi_s = [-c_buy[i] + alpha_inv[i] + gamma * c_buy[i] * beta_cash for i in 1:M]
    mu_s = [U_high_s[i] * nu_high[i] + U_low_s[i] * nu_low[i]       for i in 1:M]

    return (psi_star = psi_star, pi_s = pi_s, mu_s = mu_s)
end

function _build_persistent_subproblem(
    c_buy::Vector{Int}, q_hold::Vector{<:Real},
    r_high_s::AbstractVector{<:Real}, r_low_s::AbstractVector{<:Real},
    q_short::Float64
)
    M = length(c_buy)
    sub = Model(HiGHS.Optimizer)
    set_silent(sub)
    set_attribute(sub, "threads", 1)

    @variable(sub, y_high[1:M] >= 0)
    @variable(sub, y_low[1:M]  >= 0)
    @variable(sub, w[1:M]      >= 0)
    @variable(sub, v           >= 0)

    @constraint(sub, con_inv[i=1:M],  y_high[i] + y_low[i] + w[i] == 0.0)
    @constraint(sub, con_high[i=1:M], y_high[i] <= 0.0)
    @constraint(sub, con_low[i=1:M],  y_low[i]  <= 0.0)
    @constraint(sub, con_cash,
        sum(r_high_s[i] * y_high[i] + r_low_s[i] * y_low[i] for i in 1:M) + v >= 0.0
    )

    @objective(sub, Max,
        sum(r_high_s[i] * y_high[i] + r_low_s[i] * y_low[i] + q_hold[i] * w[i] for i in 1:M) -
        q_short * v
    )

    return (model = sub, con_inv = con_inv, con_high = con_high, con_low = con_low, con_cash = con_cash)
end

function _solve_persistent_subproblem!(
    sub_obj, s::Int, x_hat::Vector{Float64}, z_hat::Vector{Float64},
    c_buy::Vector{Int}, I0::Vector{Int},
    U_high_s::AbstractVector{<:Real}, U_low_s::AbstractVector{<:Real},
    gamma::Float64
)
    M = length(c_buy)
    cash_rhs = gamma * sum(c_buy[i] * x_hat[i] for i in 1:M)
    for i in 1:M
        set_normalized_rhs(sub_obj.con_inv[i],  Float64(I0[i] + x_hat[i]))
        set_normalized_rhs(sub_obj.con_high[i], Float64(U_high_s[i] * z_hat[i]))
        set_normalized_rhs(sub_obj.con_low[i],  Float64(U_low_s[i]  * z_hat[i]))
    end
    set_normalized_rhs(sub_obj.con_cash, Float64(cash_rhs))

    optimize!(sub_obj.model)
    @assert termination_status(sub_obj.model) in [MOI.OPTIMAL, MOI.LOCALLY_SOLVED] "Sous-problème $s non optimal"

    const_cost = -sum(c_buy[i] * (I0[i] + x_hat[i]) for i in 1:M)
    psi_star = const_cost + objective_value(sub_obj.model)

    alpha_inv = [shadow_price(sub_obj.con_inv[i])  for i in 1:M]
    nu_high   = [shadow_price(sub_obj.con_high[i]) for i in 1:M]
    nu_low    = [shadow_price(sub_obj.con_low[i])  for i in 1:M]
    beta_cash = -shadow_price(sub_obj.con_cash)
    @assert beta_cash <= 1e-6 "Le multiplicateur dual de trésorerie beta_cash doit être non-positif (<= 0)"

    dual_obj = const_cost +
               sum((I0[i] + x_hat[i]) * alpha_inv[i] for i in 1:M) +
               sum(z_hat[i] * (U_high_s[i] * nu_high[i] + U_low_s[i] * nu_low[i]) for i in 1:M) +
               cash_rhs * beta_cash

    @assert isapprox(psi_star, dual_obj; rtol=1e-4, atol=1e-2) "Erreur dualité LP au scénario $s: primal=$(psi_star), dual=$(dual_obj)"

    pi_s = [-c_buy[i] + alpha_inv[i] + gamma * c_buy[i] * beta_cash for i in 1:M]
    mu_s = [U_high_s[i] * nu_high[i] + U_low_s[i] * nu_low[i]       for i in 1:M]

    return (psi_star = psi_star, pi_s = pi_s, mu_s = mu_s)
end

"""
    solve_lshaped(...)

Résout le programme stochastique à deux étapes (neutre ou CVaR) par décomposition L-Shaped
en variante unicoupe (:singlecut, lambda = 0) ou multicoupe (:multicut, lambda in [0, 1[).
Utilise la borne supérieure exacte top-K par scénario et une phase d'amorçage sur la relaxation
LP du problème maître avant de restaurer l'intégralité de (z, x).
"""
function solve_lshaped(
    c_buy::Vector{Int}, I0::Vector{Int}, L::Vector{Int}, kappa::Vector{Float64},
    r_high::AbstractMatrix{<:Real}, r_low::AbstractMatrix{<:Real},
    V_high::AbstractMatrix{<:Real}, V_low::AbstractMatrix{<:Real},
    prob::Vector{Float64};
    mode::Symbol = :multicut,
    lambda::Float64 = 0.0, beta::Float64 = 0.95,
    B::Int = 10_000_000, K::Int = 3, m_cycles::Int = 1,
    gamma::Float64 = 0.70, q_short::Float64 = 0.05,
    delta_hold_rate::Float64 = DELTA_HOLD_RATE,
    max_iter::Int = 1000, tol::Float64 = 1e-4,
    lp_warmstart::Bool = true, lp_max_iter::Int = 25, lp_tol::Float64 = 1e-3,
    parallel::Bool = true
)
    M, S = size(r_high)
    @assert 0.0 <= lambda < 1.0 "Le paramètre lambda doit appartenir à [0, 1[ pour garantir la stricte incitation du profit espéré hors de la queue de perte"
    if mode == :singlecut && lambda > 0.0
        error("Le mode singlecut ne supporte pas lambda > 0 (CVaR non implémentée pour le problème maître unicoupe). Utilisez mode=:multicut.")
    end
    q_hold = [c_buy[i] - holding_penalty(c_buy[i]; delta_rate = delta_hold_rate) for i in 1:M]
    U_high = [floor(Int, kappa[i] * V_high[i, s]) for i in 1:M, s in 1:S]
    U_low  = [floor(Int, kappa[i] * V_low[i, s])  for i in 1:M, s in 1:S]

    # Borne supérieure valide et serrée M_s^sup : somme des K meilleurs gains potentiels par scénario
    # (puisque q_hold - c_buy = -delta_i <= 0 et -q_short * v_s <= 0)
    theta_upper = zeros(Float64, S)
    gains_buf = zeros(Float64, M)
    k_eff = min(K, M)
    for s in 1:S
        for i in 1:M
            q_max = I0[i] + min(m_cycles * L[i], fld(B, max(1, c_buy[i])))
            q_h = min(U_high[i, s], q_max)
            q_l = min(U_low[i, s], q_max - q_h)
            gains_buf[i] = max(0.0, r_high[i, s] - c_buy[i]) * q_h +
                           max(0.0, r_low[i, s]  - c_buy[i]) * q_l
        end
        sort!(gains_buf, rev=true)
        theta_upper[s] = sum(gains_buf[1:k_eff]) + 1.0
    end

    master = Model(HiGHS.Optimizer)
    set_silent(master)
    set_attribute(master, "threads", 1)
    set_attribute(master, "mip_rel_gap", min(1e-6, tol * 0.01))

    if lp_warmstart
        @variable(master, 0.0 <= z[1:M] <= 1.0)
        @variable(master, x[1:M] >= 0.0)
    else
        @variable(master, z[1:M], Bin)
        @variable(master, x[1:M] >= 0, Int)
    end

    @constraint(master, sum(z[i] for i in 1:M) <= K)
    @constraint(master, sum(c_buy[i] * x[i] for i in 1:M) <= B)
    @constraint(master, [i=1:M], x[i] <= (m_cycles * L[i]) * z[i])

    if mode == :multicut
        @variable(master, theta[s=1:S] <= theta_upper[s])
        if lambda == 0.0
            @objective(master, Max, sum(prob[s] * theta[s] for s in 1:S))
        else
            @variable(master, zeta)
            @variable(master, u[s=1:S] >= 0)
            @constraint(master, [s=1:S], u[s] + theta[s] + zeta >= 0)
            @objective(master, Max,
                (1.0 - lambda) * sum(prob[s] * theta[s] for s in 1:S) -
                lambda * (zeta + (1.0 / (1.0 - beta)) * sum(prob[s] * u[s] for s in 1:S))
            )
        end
    else
        @variable(master, theta_agg <= sum(prob[s] * theta_upper[s] for s in 1:S))
        @objective(master, Max, theta_agg)
    end

    history_UB = Float64[]
    history_LB = Float64[]
    history_phase = Symbol[]
    num_cuts = 0
    lp_iter_count = 0
    t_start = time()

    LB_best = -Inf
    best_x = zeros(Int, M)
    best_z = zeros(Int, M)
    best_psi = zeros(Float64, S)

    sub_pool = [_build_persistent_subproblem(c_buy, q_hold, r_high[:, s], r_low[:, s], q_short) for s in 1:S]

    # Helper interne d'évaluation des S sous-problèmes LP
    function eval_subproblems(x_cand::Vector{Float64}, z_cand::Vector{Float64})
        psi_v = zeros(Float64, S)
        pi_m  = zeros(Float64, M, S)
        mu_m  = zeros(Float64, M, S)
        if parallel
            Threads.@threads for s in 1:S
                res_sub = _solve_persistent_subproblem!(
                    sub_pool[s], s, x_cand, z_cand, c_buy, I0,
                    U_high[:, s], U_low[:, s], gamma
                )
                psi_v[s]   = res_sub.psi_star
                pi_m[:, s] = res_sub.pi_s
                mu_m[:, s] = res_sub.mu_s
            end
        else
            for s in 1:S
                res_sub = _solve_persistent_subproblem!(
                    sub_pool[s], s, x_cand, z_cand, c_buy, I0,
                    U_high[:, s], U_low[:, s], gamma
                )
                psi_v[s]   = res_sub.psi_star
                pi_m[:, s] = res_sub.pi_s
                mu_m[:, s] = res_sub.mu_s
            end
        end
        return psi_v, pi_m, mu_m
    end

    # Phase 1 (optionnelle) : coupes générées sur la relaxation LP du maître
    # Toutes les coupes sont globalement valides pour le MILP car Q_s(x, z) est concave à recours relativement complet sur R_+^M x [0, 1]^M.
    if lp_warmstart
        lp_LB_best = -Inf
        for k in 1:lp_max_iter
            lp_iter_count = k
            optimize!(master)
            status_lp = termination_status(master)
            @assert status_lp in [MOI.OPTIMAL, MOI.LOCALLY_SOLVED] "Maître LP non optimal à itération $k ($status_lp)"

            UB_lp = objective_value(master)
            x_lp = [max(0.0, value(x[i])) for i in 1:M]
            z_lp = [clamp(value(z[i]), 0.0, 1.0) for i in 1:M]

            psi_vals, pi_mat, mu_mat = eval_subproblems(x_lp, z_lp)
            if lambda == 0.0 || mode == :singlecut
                LB_lp = sum(prob[s] * psi_vals[s] for s in 1:S)
            else
                cvar_m = calculate_cvar_expost(psi_vals, prob, beta)
                LB_lp = (1.0 - lambda) * sum(prob[s] * psi_vals[s] for s in 1:S) - lambda * cvar_m.cvar
            end
            lp_LB_best = max(lp_LB_best, LB_lp)

            push!(history_UB, UB_lp)
            push!(history_LB, lp_LB_best)
            push!(history_phase, :LP)

            if (UB_lp - lp_LB_best) / max(1.0, abs(lp_LB_best)) <= lp_tol
                break
            end

            cuts_lp = 0
            if mode == :multicut
                theta_vals = [value(theta[s]) for s in 1:S]
                for s in 1:S
                    if theta_vals[s] > psi_vals[s] + 1e-3
                        @constraint(master,
                            theta[s] <= psi_vals[s] +
                            sum(pi_mat[i, s] * (x[i] - x_lp[i]) for i in 1:M) +
                            sum(mu_mat[i, s] * (z[i] - z_lp[i]) for i in 1:M)
                        )
                        num_cuts += 1
                        cuts_lp += 1
                    end
                end
            else
                theta_agg_val = value(theta_agg)
                agg_val = sum(prob[s] * psi_vals[s] for s in 1:S)
                if theta_agg_val > agg_val + 1e-3
                    agg_pi = [sum(prob[s] * pi_mat[i, s] for s in 1:S) for i in 1:M]
                    agg_mu = [sum(prob[s] * mu_mat[i, s] for s in 1:S) for i in 1:M]
                    @constraint(master,
                        theta_agg <= agg_val +
                        sum(agg_pi[i] * (x[i] - x_lp[i]) for i in 1:M) +
                        sum(agg_mu[i] * (z[i] - z_lp[i]) for i in 1:M)
                    )
                    num_cuts += 1
                    cuts_lp += 1
                end
            end
            cuts_lp == 0 && break
        end

        # Restauration de l'intégralité de première étape pour la Phase 2 exacte (MILP)
        for i in 1:M
            set_binary(z[i])
            set_integer(x[i])
        end
    end

    # Phase 2 : Résolution exacte du problème maître MILP
    milp_iter_count = 0
    for iter in 1:max_iter
        milp_iter_count = iter
        optimize!(master)
        status_m = termination_status(master)
        @assert status_m in [MOI.OPTIMAL, MOI.LOCALLY_SOLVED] "Problème maître non optimal à itération $iter ($status_m)"

        UB = objective_bound(master)
        push!(history_UB, UB)

        x_hat = [Float64(max(0, round(Int, value(x[i])))) for i in 1:M]
        z_hat = [Float64(clamp(round(Int, value(z[i])), 0, 1)) for i in 1:M]

        psi_vals, pi_mat, mu_mat = eval_subproblems(x_hat, z_hat)

        if lambda == 0.0 || mode == :singlecut
            LB = sum(prob[s] * psi_vals[s] for s in 1:S)
        else
            cvar_m = calculate_cvar_expost(psi_vals, prob, beta)
            LB = (1.0 - lambda) * sum(prob[s] * psi_vals[s] for s in 1:S) - lambda * cvar_m.cvar
        end
        if LB > LB_best
            LB_best = LB
            best_x = [round(Int, x_hat[i]) for i in 1:M]
            best_z = [round(Int, z_hat[i]) for i in 1:M]
            best_psi = copy(psi_vals)
        end
        push!(history_LB, LB_best)
        push!(history_phase, :MILP)

        gap = (UB - LB_best) / max(1.0, abs(LB_best))
        if gap <= tol
            solve_time = time() - t_start
            cvar_best = calculate_cvar_expost(best_psi, prob, beta)
            return (
                status = :converged, iter = lp_iter_count + milp_iter_count,
                lp_iter = lp_iter_count, milp_iter = milp_iter_count,
                num_cuts = num_cuts,
                UB = UB, LB = LB_best, obj_val = LB_best, gap = gap, time = solve_time,
                x = best_x, z = best_z,
                E_psi = sum(prob[s] * best_psi[s] for s in 1:S),
                psi_vals = best_psi,
                var_beta = cvar_best.var, cvar_beta = cvar_best.cvar,
                history_UB = history_UB, history_LB = history_LB, history_phase = history_phase
            )
        end

        cuts_added_iter = 0
        if mode == :multicut
            theta_vals = [value(theta[s]) for s in 1:S]
            for s in 1:S
                if theta_vals[s] > psi_vals[s] + 1e-4
                    @constraint(master,
                        theta[s] <= psi_vals[s] +
                        sum(pi_mat[i, s] * (x[i] - x_hat[i]) for i in 1:M) +
                        sum(mu_mat[i, s] * (z[i] - z_hat[i]) for i in 1:M)
                    )
                    num_cuts += 1
                    cuts_added_iter += 1
                end
            end
        else
            theta_agg_val = value(theta_agg)
            agg_val = sum(prob[s] * psi_vals[s] for s in 1:S)
            agg_pi = [sum(prob[s] * pi_mat[i, s] for s in 1:S) for i in 1:M]
            agg_mu = [sum(prob[s] * mu_mat[i, s] for s in 1:S) for i in 1:M]
            if theta_agg_val > agg_val + 1e-4
                @constraint(master,
                    theta_agg <= agg_val +
                    sum(agg_pi[i] * (x[i] - x_hat[i]) for i in 1:M) +
                    sum(agg_mu[i] * (z[i] - z_hat[i]) for i in 1:M)
                )
                num_cuts += 1
                cuts_added_iter += 1
            end
        end

        if cuts_added_iter == 0
            solve_time = time() - t_start
            cvar_best = calculate_cvar_expost(best_psi, prob, beta)
            return (
                status = :converged, iter = lp_iter_count + milp_iter_count,
                lp_iter = lp_iter_count, milp_iter = milp_iter_count,
                num_cuts = num_cuts,
                UB = UB, LB = LB_best, obj_val = LB_best, gap = gap, time = solve_time,
                x = best_x, z = best_z,
                E_psi = sum(prob[s] * best_psi[s] for s in 1:S),
                psi_vals = best_psi,
                var_beta = cvar_best.var, cvar_beta = cvar_best.cvar,
                history_UB = history_UB, history_LB = history_LB, history_phase = history_phase
            )
        end
    end

    solve_time = time() - t_start
    cvar_best = calculate_cvar_expost(best_psi, prob, beta)
    return (
        status = :max_iter, iter = lp_iter_count + milp_iter_count,
        lp_iter = lp_iter_count, milp_iter = milp_iter_count,
        num_cuts = num_cuts,
        UB = history_UB[end], LB = LB_best, obj_val = LB_best,
        gap = (history_UB[end] - LB_best) / max(1.0, abs(LB_best)),
        time = solve_time, x = best_x, z = best_z,
        E_psi = sum(prob[s] * best_psi[s] for s in 1:S),
        psi_vals = best_psi,
        var_beta = cvar_best.var, cvar_beta = cvar_best.cvar,
        history_UB = history_UB, history_LB = history_LB, history_phase = history_phase
    )
end

end # module
