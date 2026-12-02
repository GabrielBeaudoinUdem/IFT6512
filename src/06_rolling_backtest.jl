# ==============================================================================
# Script 06: Backtest Glissant Hors-Échantillon (29 Jours Complets) & 4 Sensibilités
# Projet IFT 6512 - Programmation stochastique (Automne 2026)
# Étudiant : Gabriel Beaudoin
# ==============================================================================

include("00_config.jl")
include("02_model_smilp.jl")

using .Config
using .ModelSMILP
using JuMP
using HiGHS
using CSV
using DataFrames
using Statistics
using Printf
using Random
ENV["GKSwstype"] = "100"
using Plots
using StatsPlots

Random.seed!(RANDOM_SEED)

println("================================================================================")
println("CHARGEMENT DES DONNÉES DU TEST (29 JOURS COMPLETS) ET D'ENTRAÎNEMENT")
println("================================================================================")

df_mapping   = CSV.read("data/mapping_f2p_100.csv", DataFrame)
df_scenarios = CSV.read("data/scenarios_train_334.csv", DataFrame)
df_test      = CSV.read("data/test_30d.csv", DataFrame)

# Vérification des jours incomplets (objets sans enregistrement API imputés à volume nul)
n_missing_api = [count(r -> r.real_v_high + r.real_v_low == 0,
                       eachrow(df_test[df_test.test_day .== t, :])) for t in 1:30]
println("Objets sans enregistrement API par jour de test (1..30) : ", n_missing_api)
@assert all(n_missing_api[1:29] .== 0) "Données manquantes inattendues avant le jour 30"
const T_TEST = 29 # Jour 30 (2026-10-14) exclu : 28 objets absents de l'API (imputés à volume nul)

M = length(F2P_ITEMS_100)
S = 334

id_to_idx = Dict(item.id => i for (i, item) in enumerate(F2P_ITEMS_100))
L     = [df_mapping[df_mapping.id .== item.id, :buy_limit][1] for item in F2P_ITEMS_100]
kappa = [item.kappa for item in F2P_ITEMS_100]
c_buy = [df_scenarios[(df_scenarios.scenario_id .== 1) .& (df_scenarios.item_id .== item.id), :c_buy][1] for item in F2P_ITEMS_100]
I0    = zeros(Int, M)

# Facteurs historiques de transition rho_high et rho_low et séries de référence (M x S)
rho_high = zeros(Float64, M, S)
rho_low  = zeros(Float64, M, S)
r_high   = zeros(Int, M, S)
r_low    = zeros(Int, M, S)
V_high   = zeros(Int, M, S)
V_low    = zeros(Int, M, S)
prob     = fill(1.0 / S, S)

for row in eachrow(df_scenarios)
    i = id_to_idx[row.item_id]
    s = row.scenario_id
    rho_high[i, s] = row.rho_high
    rho_low[i, s]  = row.rho_low
    r_high[i, s]   = row.proj_r_high
    r_low[i, s]    = row.proj_r_low
    V_high[i, s]   = row.proj_v_high
    V_low[i, s]    = row.proj_v_low
end

println("✓ Données historiques et jeu de test $(T_TEST) jours complets chargés.")

println("\n================================================================================")
println("SIMULATION DU BACKTEST SUR $(T_TEST) JOURS COMPLETS (4 POLITIQUES DÉCISIONNELLES)")
println("================================================================================")

policies = [:RP, :CVaR, :EV, :Naive]
policy_labels = Dict(
    :RP    => "1. Stochastique Neutre (RP, lambda = 0.0)",
    :CVaR  => "2. Stochastique Averse (CVaR, lambda = 0.30)",
    :EV    => "3. Déterministe Valeur Moyenne (EV)",
    :Naive => "4. Benchmark Naïf (Profit espéré par case)"
)

policy_labels_latex = Dict(
    :RP    => "1. Stochastique neutre (RP, \$\\lambda=0{,}0\$)",
    :CVaR  => "2. Stochastique averse (CVaR, \$\\lambda=0{,}30\$)",
    :EV    => "3. Déterministe valeur moyenne (EV)",
    :Naive => "\\shortstack[l]{4. Benchmark naïf (profit espéré\\\\\\quad par case sans absorption)}"
)

# Structures de suivi des performances
nav_history      = Dict(p => zeros(Float64, T_TEST + 1) for p in policies) # NAV au jour 0..T_TEST
cash_history     = Dict(p => zeros(Float64, T_TEST + 1) for p in policies)
inv_slots_hist   = Dict(p => zeros(Int, T_TEST) for p in policies)
carry_slots_hist = Dict(p => zeros(Int, T_TEST) for p in policies)
daily_pnl_hist   = Dict(p => zeros(Float64, T_TEST) for p in policies)
pnl_item_hist    = Dict(p => zeros(Float64, M) for p in policies)
x_hist           = Dict(p => zeros(Int, M, T_TEST) for p in policies)
carryover_items  = Dict(p => Dict{String, Int}() for p in policies)
selected_items_hist = Dict(p => Dict{String, Int}() for p in policies)

# Résolution du sous-problème de clôture du soir (entier)
function solve_evening_real(
    c_buy_t::Vector{Int}, I0_t::Vector{Int},
    z_t::Vector{Int}, x_t::Vector{Int},
    r_real_high::Vector{Int}, r_real_low::Vector{Int},
    U_real_high::Vector{Int}, U_real_low::Vector{Int};
    gamma::Float64 = 0.70, q_short::Float64 = 0.05
)
    M = length(c_buy_t)
    q_hold_t = [c_buy_t[i] - holding_penalty(c_buy_t[i]) for i in 1:M]
    
    sub = Model(HiGHS.Optimizer)
    set_silent(sub)
    set_attribute(sub, "threads", 1)
    
    @variable(sub, y_h[1:M] >= 0, Int)
    @variable(sub, y_l[1:M] >= 0, Int)
    @variable(sub, w[1:M]   >= 0, Int)
    @variable(sub, v >= 0)
    
    @constraint(sub, [i=1:M], y_h[i] + y_l[i] + w[i] == I0_t[i] + x_t[i])
    @constraint(sub, [i=1:M], y_h[i] <= U_real_high[i] * z_t[i])
    @constraint(sub, [i=1:M], y_l[i] <= U_real_low[i]  * z_t[i])
    @constraint(sub, con_cash,
        sum(r_real_high[i] * y_h[i] + r_real_low[i] * y_l[i] for i in 1:M) + v >=
        gamma * sum(c_buy_t[i] * x_t[i] for i in 1:M)
    )
    
    @objective(sub, Max,
        sum(r_real_high[i] * y_h[i] + r_real_low[i] * y_l[i] + q_hold_t[i] * w[i] for i in 1:M) -
        q_short * v
    )
    
    optimize!(sub)
    @assert termination_status(sub) in [MOI.OPTIMAL, MOI.LOCALLY_SOLVED] "Sous-problème du soir non optimal"
    
    y_h_sol = [round(Int, value(y_h[i])) for i in 1:M]
    y_l_sol = [round(Int, value(y_l[i])) for i in 1:M]
    w_sol   = [round(Int, value(w[i]))   for i in 1:M]
    
    # Assertion de conservation physique stricte
    @assert all(y_h_sol .+ y_l_sol .+ w_sol .== I0_t .+ x_t) "Violation conservation des stocks !"
    
    revenue = sum(r_real_high[i] * y_h_sol[i] + r_real_low[i] * y_l_sol[i] for i in 1:M)
    return (y_h = y_h_sol, y_l = y_l_sol, w = w_sol, revenue = revenue)
end

# format_gp et format_signed_gp importées directement depuis Config

policy_logs = Dict{Symbol, String}()
policy_lock = ReentrantLock()

Threads.@threads for pol in policies
    io = IOBuffer()
    println(io, "--- Exécution du Backtest pour : $(policy_labels[pol]) ---")
    
    # État initial au jour 1 (t = 1)
    B_t = Float64(BUDGET_INIT)
    I0_t = zeros(Int, M)
    q_prev = zeros(Float64, M)
    nav_history[pol][1]  = B_t
    cash_history[pol][1] = B_t
    
    for t in 1:T_TEST
        df_test_t = df_test[df_test.test_day .== t, :]
        c_buy_t = [df_test_t[df_test_t.item_id .== item.id, :c_buy][1] for item in F2P_ITEMS_100]
        
        # Projection des 334 scénarios de la journée à partir de c_buy_t et des ratios historiques
        # NOTE MÉTHODOLOGIQUE : Les revenus (r_high_t, r_low_t) sont reprojetés à partir des prix
        # du matin c_buy_t[i] et des facteurs de transition historiques rho_{high,low}, assurant
        # une cohérence temporelle avec les niveaux de prix du jour t.
        # En revanche, les volumes d'échange (V_high, V_low) utilisés pour le calcul des capacités
        # d'absorption U_i^s = floor(kappa_i * V_i^s) proviennent de la distribution empirique
        # stationnaire des 334 scénarios d'entraînement. Cette approximation est justifiée par le
        # fait que les volumes de transaction au Grand Exchange OSRS sont largement indépendants
        # des niveaux de prix (déterminés par la demande de consommation du jeu, non par le prix).
        # Ce choix préserve la diversité scénarielle complète des volumes observés sur 334 jours.
        r_high_t = zeros(Int, M, S)
        r_low_t  = zeros(Int, M, S)
        for s in 1:S
            for i in 1:M
                p_h = max(1, round(Int, c_buy_t[i] * rho_high[i, s]))
                p_l = max(1, round(Int, c_buy_t[i] * rho_low[i, s]))
                r_high_t[i, s] = p_h - tax_ge(p_h)
                r_low_t[i, s]  = p_l - tax_ge(p_l)
            end
        end
        
        # Décision du matin (z_t, x_t) selon la politique
        z_t = zeros(Int, M)
        x_t = zeros(Int, M)
        
        if pol == :RP
            res_morn = solve_lshaped(
                c_buy_t, I0_t, L, kappa,
                r_high_t, r_low_t, V_high, V_low, prob;
                mode = :singlecut, B = floor(Int, B_t), K = 3, lambda = 0.0,
                tol = 1e-5, parallel = false
            )
            z_t, x_t = res_morn.z, res_morn.x
        elseif pol == :CVaR
            res_morn = solve_lshaped(
                c_buy_t, I0_t, L, kappa,
                r_high_t, r_low_t, V_high, V_low, prob;
                mode = :multicut, B = floor(Int, B_t), K = 3, lambda = 0.30, beta = 0.95,
                tol = 1e-5, parallel = false
            )
            z_t, x_t = res_morn.z, res_morn.x
        elseif pol == :EV
            mean_rh = [mean(r_high_t[i, :]) for i in 1:M]
            mean_rl = [mean(r_low_t[i, :])  for i in 1:M]
            mean_Vh = [mean(V_high[i, :])   for i in 1:M]
            mean_Vl = [mean(V_low[i, :])    for i in 1:M]
            res_morn = solve_extensive_smilp(
                c_buy_t, I0_t, L, kappa,
                reshape(mean_rh, M, 1), reshape(mean_rl, M, 1),
                reshape(mean_Vh, M, 1), reshape(mean_Vl, M, 1), [1.0];
                B = floor(Int, B_t), K = 3, lambda = 0.0
            )
            z_t, x_t = res_morn.z, res_morn.x
        elseif pol == :Naive
            # Heuristique réaliste d'un joueur ignorant la profondeur U_i^{s,m} :
            # classe les objets par profit net espéré par case = spread * min(quota résiduel, floor((B_t/3)/c_buy_t))
            mean_spreads = [mean(r_high_t[i, :]) - c_buy_t[i] for i in 1:M]
            slot_profit = [
                max(0.0, mean_spreads[i]) * min(max(0, L[i] - I0_t[i]), fld(floor(Int, B_t / 3.0), max(1, c_buy_t[i])))
                for i in 1:M
            ]
            slots_used = 0
            for i in 1:M
                if I0_t[i] > 0 && slots_used < 3
                    z_t[i] = 1
                    slots_used += 1
                end
            end
            perm = sortperm(slot_profit, rev=true)
            for idx_p in perm
                if slots_used >= 3; break; end
                if z_t[idx_p] == 0 && slot_profit[idx_p] > 0
                    z_t[idx_p] = 1
                    slots_used += 1
                end
            end
            # Allouer le budget disponible à parts égales entre les cases retenues
            chosen = findall(z_t .== 1)
            active_buyers = [i for i in chosen if mean_spreads[i] > 0 && I0_t[i] < L[i]]
            b_per_slot = length(active_buyers) > 0 ? B_t / length(active_buyers) : 0.0
            for i in active_buyers
                rem_quota = max(0, L[i] - I0_t[i])
                x_max = min(rem_quota, floor(Int, b_per_slot / max(1, c_buy_t[i])))
                x_t[i] = max(0, x_max)
            end
        end
        
        # Révélation du soir : cours réels du jour 335+t
        r_real_h = [df_test_t[df_test_t.item_id .== item.id, :real_r_high][1] for item in F2P_ITEMS_100]
        r_real_l = [df_test_t[df_test_t.item_id .== item.id, :real_r_low][1]  for item in F2P_ITEMS_100]
        v_real_h = [df_test_t[df_test_t.item_id .== item.id, :real_v_high][1] for item in F2P_ITEMS_100]
        v_real_l = [df_test_t[df_test_t.item_id .== item.id, :real_v_low][1]  for item in F2P_ITEMS_100]
        U_real_h = [floor(Int, kappa[i] * v_real_h[i]) for i in 1:M]
        U_real_l = [floor(Int, kappa[i] * v_real_l[i]) for i in 1:M]
        
        res_even = solve_evening_real(
            c_buy_t, I0_t, z_t, x_t,
            r_real_h, r_real_l, U_real_h, U_real_l
        )
        
        # Transition physique d'état vers t+1
        cost_purchases = sum(c_buy_t[i] * x_t[i] for i in 1:M)
        B_next = B_t - cost_purchases + res_even.revenue
        I0_next = res_even.w
        
        q_hold_t = [c_buy_t[i] - holding_penalty(c_buy_t[i]) for i in 1:M]
        nav_t = B_next + sum(q_hold_t[i] * I0_next[i] for i in 1:M)
        
        pnl_t = nav_t - nav_history[pol][t]
        pnl_i = [r_real_h[i] * res_even.y_h[i] + r_real_l[i] * res_even.y_l[i] -
                 c_buy_t[i] * x_t[i] + q_hold_t[i] * res_even.w[i] - q_prev[i] * I0_t[i] for i in 1:M]
        @assert isapprox(sum(pnl_i), pnl_t; atol=1e-6) "Décomposition PnL par objet incohérente !"
        pnl_item_hist[pol] .+= pnl_i
        x_hist[pol][:, t] = x_t
        carry_slots_hist[pol][t] = count(i -> z_t[i] == 1 && I0_t[i] > 0, 1:M)
        q_prev = Float64.(q_hold_t)

        if pol == :EV
            sel_str = join(["$(F2P_ITEMS_100[i].name)($(x_t[i]))" for i in findall(z_t .== 1)], ", ")
            @printf(io, "    [EV J%2d] B_t = %5.2f M | %s\n", t, B_t / 1e6, sel_str)
        end

        daily_pnl_hist[pol][t] = pnl_t
        nav_history[pol][t+1]  = nav_t
        cash_history[pol][t+1] = B_next
        inv_slots_hist[pol][t] = count(x -> x > 0, I0_next)
        for i in 1:M
            if z_t[i] == 1
                nm = F2P_ITEMS_100[i].name
                selected_items_hist[pol][nm] = get(selected_items_hist[pol], nm, 0) + 1
            end
            if I0_next[i] > 0
                nm = F2P_ITEMS_100[i].name
                carryover_items[pol][nm] = get(carryover_items[pol], nm, 0) + 1
            end
        end
        
        B_t = B_next
        I0_t = I0_next
        
        if t % 5 == 0 || t == 1 || t == T_TEST
            @printf(io, "  Jour %2d/%d : NAV = %s GP (Cash = %s GP, Objets reportés = %d)\n",
                t, T_TEST, format_gp(nav_t), format_gp(B_next), count(x -> x > 0, I0_next))
        end
    end
    
    total_profit = nav_history[pol][T_TEST + 1] - BUDGET_INIT
    avg_blocked = mean(inv_slots_hist[pol])
    avg_carry_slots = mean(carry_slots_hist[pol])
    carry_sorted = sort(collect(carryover_items[pol]), by = x -> -x[2])
    sel_sorted   = sort(collect(selected_items_hist[pol]), by = x -> -x[2])
    println(io, @sprintf("✓ Fin du backtest %s : NAV_%d = %s GP | Profit net = %s GP | Objets reportés moy = %.2f | Cases mobilisées par report = %.2f",
        pol, T_TEST, format_gp(nav_history[pol][T_TEST + 1]), format_signed_gp(total_profit), avg_blocked, avg_carry_slots))
    println(io, "  Objets sélectionnés (jours) : ", join(["$(k) ($(v))" for (k, v) in sel_sorted], ", "))
    println(io, "  Reports d'invendus par objet : ", isempty(carry_sorted) ? "aucun" : join(["$(k) ($(v) j)" for (k, v) in carry_sorted], ", "), "\n")
    
    lock(policy_lock) do
        policy_logs[pol] = String(take!(io))
    end
end

for pol in policies
    print(policy_logs[pol])
    flush(stdout)
end

# Décomposition exacte de la contribution des runes élémentaires à 5 GP (Fire, Water, Air, Earth)
idx_runes5 = [id_to_idx[id] for id in (554, 555, 556, 557)]
println("--- Décomposition exacte de la part des runes à 5 GP ($(T_TEST) jours) ---")
for pol in policies
    tot = sum(pnl_item_hist[pol])
    r_pnl = sum(pnl_item_hist[pol][idx_runes5])
    r_qty = sum(x_hist[pol][idx_runes5, :])
    println(@sprintf("  %-6s : runes 5 GP = %+10.0f GP / %+10.0f GP (%5.1f %%) | unités achetées = %s",
        pol, r_pnl, tot, 100.0 * r_pnl / tot, format_gp(r_qty)))
end

println("\n================================================================================")
println("GÉNÉRATION DE LA FIGURE 5 ET DU TABLEAU 5 LATEX")
println("================================================================================")

# Figure 5 : Évolution de la NAV sur 29 jours complets (Fig 5)
days = 0:T_TEST
p5 = plot(days, nav_history[:RP] ./ 1e6,
    label="RP (λ = 0,0)", lw=2.5, color=:navy, marker=:circle, markersize=3,
    left_margin=8Plots.mm, bottom_margin=5Plots.mm, top_margin=2Plots.mm, right_margin=4Plots.mm)
plot!(p5, days, nav_history[:CVaR] ./ 1e6,
    label="CVaR (λ = 0,30)", lw=2.5, color=:forestgreen, marker=:square, markersize=3)
plot!(p5, days, nav_history[:EV] ./ 1e6,
    label="EV (déterministe)", lw=2.0, color=:goldenrod, ls=:dash)
plot!(p5, days, nav_history[:Naive] ./ 1e6,
    label="Benchmark naïf (profit/case)", lw=2.0, color=:crimson, ls=:dot)
hline!(p5, [BUDGET_INIT / 1e6], label="Capital initial (10 M GP)", color=:black, lw=1.2, ls=:dashdot)
xlabel!(p5, "Jours hors-échantillon (test $(T_TEST) jours)")
ylabel!(p5, "Valeur liquidative NAV (millions GP)")
savefig(p5, "results/figures/fig5_backtest_nav_30d.pdf")
println("✓ Figure 5 générée dans results/figures/fig5_backtest_nav_30d.pdf")

# Tableau 5 LaTeX : Performances comparées des 4 politiques
tab5_rows = String[]
println("\n--- Statistiques détaillées du Backtest ($(T_TEST) jours complets) ---")
for pol in policies
    nav_fin = nav_history[pol][T_TEST + 1]
    pnl_tot = nav_fin - BUDGET_INIT
    pnls = daily_pnl_hist[pol]
    m_pnl = mean(pnls)
    s_pnl = std(pnls)
    se_pnl = s_pnl / sqrt(length(pnls))
    # Ratio journalier PnL_moy / s_PnL
    daily_ratio = s_pnl > 0 ? (m_pnl / s_pnl) : 0.0
    worst_loss = minimum(pnls)
    avg_block = mean(inv_slots_hist[pol])
    tot_block = sum(inv_slots_hist[pol])

    println(@sprintf("  %-44s | %dj: %+10.0f GP (moy %7.0f ± %5.0f GP/j, ratio/j %.2f, pire %+8.0f GP, %2d reports = %.2f/j)",
        policy_labels[pol], T_TEST, pnl_tot, m_pnl, se_pnl, daily_ratio, worst_loss, tot_block, avg_block))
    
    pnl_int = round(Int, pnl_tot)
    pnl_fmt = pnl_int >= 0 ? "\$+\$" * format_gp(pnl_int) : "\$-\$" * format_gp(abs(pnl_int))
    worst_int = round(Int, worst_loss)
    worst_fmt = worst_int < 0 ? "\$-\$" * format_gp(abs(worst_int)) : format_gp(worst_int)

    push!(tab5_rows, @sprintf("%s & %s GP & %s GP & %s & %s GP & %s \\\\",
        policy_labels_latex[pol],
        format_gp(nav_fin),
        pnl_fmt,
        replace(@sprintf("%.2f", daily_ratio), "." => "{,}"),
        worst_fmt,
        replace(@sprintf("%.2f", avg_block), "." => "{,}")
    ))
end

# Fonctions pures Julia pour le calcul exact des p-valeurs (Student-t à df réel et Normale)
function _simpson_integral(f, a::Float64, b::Float64, n::Int = 2000)
    b <= a && return 0.0
    h = (b - a) / n
    s = f(a) + f(b)
    for k in 1:(n - 1)
        s += (isodd(k) ? 4.0 : 2.0) * f(a + k * h)
    end
    return s * h / 3.0
end

function _student_t_one_sided_p(t_val::Float64, df::Real)
    f(w) = (1.0 - w^2)^(0.5 * df - 1.0)
    denom = _simpson_integral(f, 0.0, 1.0, 2000)
    w0 = abs(t_val) / sqrt(df + t_val^2)
    tail = 0.5 * _simpson_integral(f, w0, 1.0, 2000) / denom
    return t_val >= 0.0 ? tail : 1.0 - tail
end

function _normal_one_sided_p(z_val::Float64)
    az = abs(z_val)
    if az > 8.0
        tail = exp(-0.5 * az^2) / (az * sqrt(2.0 * pi))
    else
        g(u) = exp(-0.5 * u^2)
        tail = 0.5 - _simpson_integral(g, 0.0, az, 2000) / sqrt(2.0 * pi)
    end
    return z_val >= 0.0 ? tail : 1.0 - tail
end

# Test statistique apparié bilatéral (RP vs EV) sur les T_TEST jours hors-échantillon
let
    d     = daily_pnl_hist[:RP] .- daily_pnl_hist[:EV]
    n     = length(d)
    dbar  = mean(d)
    sd    = std(d)
    se    = sd / sqrt(n)
    t_iid = dbar / se
    p_iid = 2.0 * _student_t_one_sided_p(abs(t_iid), n - 1)

    # Autocorrélation d'ordre 1 (estimateur ACF standard) et taille effective n_eff
    r1     = sum((d[1:end-1] .- dbar) .* (d[2:end] .- dbar)) / sum((d .- dbar) .^ 2)
    r1p    = max(r1, 0.0)
    n_eff  = n * (1.0 - r1p) / (1.0 + r1p)
    se_ar1 = sd / sqrt(n_eff)
    t_ar1  = dbar / se_ar1
    p_ar1  = 2.0 * _student_t_one_sided_p(abs(t_ar1), n_eff - 1.0)

    # Wilcoxon signé bilatéral (avec correction d'ex æquo, approximation normale)
    nz_diffs = filter(!=(0.0), d)
    abs_d    = abs.(nz_diffs)
    perm_d   = sortperm(abs_d)
    ranks    = zeros(Float64, length(nz_diffs))
    tie_adj  = 0.0
    i_r = 1
    while i_r <= length(nz_diffs)
        j_r = i_r
        while j_r < length(nz_diffs) && isapprox(abs_d[perm_d[j_r+1]], abs_d[perm_d[i_r]]; atol=1e-6)
            j_r += 1
        end
        t_k = j_r - i_r + 1
        tie_adj += (t_k^3 - t_k) / 48.0
        avg_r = 0.5 * (i_r + j_r)
        for k_r in i_r:j_r
            ranks[perm_d[k_r]] = avg_r
        end
        i_r = j_r + 1
    end
    w_plus = sum(ranks[k] for k in eachindex(nz_diffs) if nz_diffs[k] > 0.0; init=0.0)
    n_nz   = length(nz_diffs)
    mu_w   = n_nz * (n_nz + 1) / 4.0
    sig_w  = sqrt(n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0 - tie_adj)
    z_w    = (w_plus - mu_w) / sig_w
    p_wil  = 2.0 * _normal_one_sided_p(abs(z_w))

    println(@sprintf(
        "✓ RP - EV (%d j) : total = %+.0f GP | moy = %+.0f ± %.0f GP/j | RP>EV = %d/%d j | t_iid = %.2f (p_bilat = %.3f) | r1 = %.3f, n_eff = %.1f, ET_AR1 = %.0f, t_AR1 = %.2f (p_bilat = %.3f) | Wilcoxon W+ = %.1f (n_nz=%d, z=%.2f, p_bilat = %.3f)",
        n, sum(d), dbar, se, count(>(0.0), d), n, t_iid, p_iid, r1, n_eff, se_ar1, t_ar1, p_ar1, w_plus, n_nz, z_w, p_wil
    ))
end

tab5_content = """
\\begin{table}[!htbp]
\\centering
\\scriptsize
\\setlength{\\tabcolsep}{2.5pt}
\\caption{Performances comparées des politiques en \\emph{backtest} hors-échantillon (\$$(T_TEST)\$~jours complets, \$B_0 = 10\\,\\text{M~GP}\$, \$K = 3\$ ; ratio journalier \$\\overline{\\text{PnL}}/s\$)}
\\label{tab:backtest_performance}
\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrr@{}}
\\toprule
\\textbf{Politique} & \\textbf{\$\\text{NAV}_{$(T_TEST)}\$ finale} & \\textbf{Profit net} & \\textbf{\$\\overline{\\text{PnL}}/s\$ (j)} & \\textbf{Pire perte} & \\textbf{Objets reportés (/j)} \\\\
\\midrule
$(join(tab5_rows, "\n"))
\\bottomrule
\\end{tabular*}
\\end{table}
"""

open("results/tables/tab5_backtest_performance.tex", "w") do f
    write(f, tab5_content)
end
println("✓ Tableau 5 généré dans results/tables/tab5_backtest_performance.tex")

println("\n================================================================================")
println("PARTIE B : LES 4 ANALYSES DE SENSIBILITÉ (FIGURE 6 EN 2x2 PANELS)")
println("================================================================================")

# 1. Sensibilité K in [1, 2, 3, 5, 8]
K_list = [1, 2, 3, 5, 8]
pnl_K = zeros(Float64, length(K_list))
port_K = Vector{String}(undef, length(K_list))
Threads.@threads for idx in eachindex(K_list)
    k_val = K_list[idx]
    res_k = solve_lshaped(
        c_buy, I0, L, kappa,
        r_high, r_low, V_high, V_low, prob;
        mode = :singlecut, K = k_val, lambda = 0.0, tol = 1e-5, parallel = false
    )
    pnl_K[idx] = res_k.obj_val
    port_K[idx] = join([@sprintf("%s (%d)", F2P_ITEMS_100[i].name, res_k.x[i]) for i in findall(res_k.z .== 1)], ", ")
end
delta_bond = (pnl_K[findfirst(==(8), K_list)] - pnl_K[findfirst(==(3), K_list)]) * 14
res_k3_sat = solve_lshaped(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode=:singlecut, B = 50_000_000, K = 3, lambda = 0.0, tol = 1e-5, parallel = false)
res_k8_sat = solve_lshaped(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode=:singlecut, B = 50_000_000, K = 8, lambda = 0.0, tol = 1e-5, parallel = false)
delta_bond_sat = (res_k8_sat.obj_val - res_k3_sat.obj_val) * 14
println(@sprintf("Gain espéré sur 14 jours (K=8 vs K=3) à B=10M : %.0f GP | à saturation F2P (B>=25M) : %.0f GP (voir data/bond_13190.csv dans 07_diagnostics.jl)",
    delta_bond, delta_bond_sat))
println("  Portefeuille K = 8 (B = 10M) : ", port_K[findfirst(==(8), K_list)])

const SENS_PLOT_KW = (
    titlefontsize=13, guidefontsize=11, tickfontsize=10,
    left_margin=5Plots.mm, bottom_margin=4Plots.mm, top_margin=3Plots.mm, right_margin=3Plots.mm
)

p_s1 = plot(K_list, pnl_K ./ 1e3,
    marker=:circle, markersize=5, lw=2, color=:navy, legend=false,
    xticks=K_list,
    title="Cases K"; SENS_PLOT_KW...)
xlabel!(p_s1, "Nombre de cases K")
ylabel!(p_s1, "Profit espéré (kGP/j)")

# 2. Sensibilité Budget B in [0.5M, 1M, 2.5M, 5M, 10M, 25M, 50M]
B_list = [500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000]
B_labels = ["0.5M", "1M", "2.5M", "5M", "10M", "25M", "50M"]
pnl_B = zeros(Float64, length(B_list))
ev_B  = zeros(Float64, length(B_list))
eev_B = zeros(Float64, length(B_list))
vss_B = zeros(Float64, length(B_list))
cap_B = zeros(Int, length(B_list))
port_B_str = Vector{String}(undef, length(B_list))

mean_rh_static = reshape([mean(r_high[i, :]) for i in 1:M], M, 1)
mean_rl_static = reshape([mean(r_low[i, :])  for i in 1:M], M, 1)
mean_Vh_static = reshape([mean(V_high[i, :]) for i in 1:M], M, 1)
mean_Vl_static = reshape([mean(V_low[i, :])  for i in 1:M], M, 1)

Threads.@threads for idx in eachindex(B_list)
    b_val = B_list[idx]
    res_b = solve_extensive_smilp(
        c_buy, I0, L, kappa,
        r_high, r_low, V_high, V_low, prob;
        B = b_val, lambda = 0.0
    )
    res_ev_b = solve_extensive_smilp(
        c_buy, I0, L, kappa,
        mean_rh_static, mean_rl_static, mean_Vh_static, mean_Vl_static, [1.0];
        B = b_val, lambda = 0.0
    )
    res_eev_b = solve_extensive_smilp(
        c_buy, I0, L, kappa,
        r_high, r_low, V_high, V_low, prob;
        B = b_val, lambda = 0.0,
        fixed_first_stage = (res_ev_b.z, res_ev_b.x)
    )
    pnl_B[idx] = res_b.obj_val
    ev_B[idx]  = res_ev_b.obj_val
    eev_B[idx] = res_eev_b.obj_val
    vss_B[idx] = res_b.obj_val - res_eev_b.obj_val
    cap_B[idx] = sum(c_buy[i] * res_b.x[i] for i in 1:M)

    chosen_idx = findall(res_b.z .== 1)
    items_desc = [
        @sprintf("\\mbox{\\emph{%s}\\,(%s)}", F2P_ITEMS_100[i].name, format_gp(res_b.x[i]))
        for i in chosen_idx
    ]
    port_B_str[idx] = join(items_desc, ", ")
end

println("\n--- Synthèse de la Sensibilité au Budget B (0.5M à 50M GP) ---")
tab6_rows = String[]
for idx in eachindex(B_list)
    b_val = B_list[idx]
    util_pct = 100.0 * cap_B[idx] / b_val
    roi_pct  = 100.0 * pnl_B[idx] / b_val
    println(@sprintf("  B = %6s GP | Cap = %10s GP (%5.1f%%) | RP = %8s GP (ROI %5.2f%%) | EEV = %8s GP | VSS = %6s GP | %s",
        B_labels[idx], format_gp(cap_B[idx]), util_pct, format_gp(pnl_B[idx]), roi_pct,
        format_gp(eev_B[idx]), format_gp(vss_B[idx]), port_B_str[idx]))
    push!(tab6_rows, @sprintf("%s & %s (%s\\,\\%%) & %s (%s\\,\\%%) & %s & %s & %s \\\\",
        replace(B_labels[idx], "." => "{,}"),
        format_gp(cap_B[idx]), replace(@sprintf("%.1f", util_pct), "." => "{,}"),
        format_gp(pnl_B[idx]), replace(@sprintf("%.2f", roi_pct), "." => "{,}"),
        format_gp(eev_B[idx]),
        format_gp(round(Int, vss_B[idx])),
        port_B_str[idx]
    ))
end

tab6_content = """
\\begin{table}[!htbp]
\\centering
\\footnotesize
\\setlength{\\tabcolsep}{2.6pt}
\\renewcommand{\\arraystretch}{1.15}
\\caption{Impact du budget initial sur l'allocation et la VSS (régime statique, \$\\lambda = 0\$, \$K = 3\$, \$|\\mathcal{S}| = 334\$)}
\\label{tab:budget_regimes}
\\begin{tabularx}{\\textwidth}{@{}lrrrr>{\\raggedright\\arraybackslash}X@{}}
\\toprule
\\shortstack[l]{\\textbf{Budget}\\\\\\textbf{\$B\$ (GP)}} & \\shortstack[r]{\\textbf{Capital engagé}\\\\\\textbf{(GP ; \\% de \$B\$)}} & \\shortstack[r]{\\textbf{Profit RP (GP)}\\\\\\textbf{(RP\$/B\$/j)}} & \\shortstack[r]{\\textbf{\$\\text{EEV}\$}\\\\\\textbf{(GP)}} & \\shortstack[r]{\\textbf{\$\\text{VSS}\$}\\\\\\textbf{(GP)}} & \\shortstack[l]{\\textbf{Portefeuille optimal \$\\text{RP}\$}\\\\\\textbf{(\$x_i^*\$ unités)}} \\\\
\\midrule
$(join(tab6_rows, "\n\\addlinespace[3pt]\n"))
\\bottomrule
\\end{tabularx}
\\end{table}
"""

open("results/tables/tab6_budget_regimes.tex", "w") do f
    write(f, tab6_content)
end
println("✓ Tableau 6 généré dans results/tables/tab6_budget_regimes.tex")

p_s2 = plot(B_list ./ 1e6, pnl_B ./ 1e3,
    xscale=:log10,
    xticks=([0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0], ["0,5", "1", "2,5", "5", "10", "25", "50"]),
    marker=:square, markersize=5, lw=2, color=:forestgreen, legend=false,
    title="Budget B"; SENS_PLOT_KW...)
xlabel!(p_s2, "Budget B (M GP, éch. log)")
ylabel!(p_s2, "Profit espéré (kGP/j)")

# 3. Sensibilité m_cycles in [1, 2, 3, 6]
m_list = [1, 2, 3, 6]
pnl_m = zeros(Float64, length(m_list))
port_m = Vector{String}(undef, length(m_list))
Threads.@threads for idx in eachindex(m_list)
    m_val = m_list[idx]
    res_m = solve_lshaped(
        c_buy, I0, L, kappa,
        r_high, r_low, V_high, V_low, prob;
        mode = :singlecut, m_cycles = m_val, lambda = 0.0, tol = 1e-5, parallel = false
    )
    pnl_m[idx] = res_m.obj_val
    port_m[idx] = join([@sprintf("%s (%d)", F2P_ITEMS_100[i].name, res_m.x[i]) for i in findall(res_m.z .== 1)], ", ")
end
for idx in eachindex(m_list)
    println(@sprintf("  Cycles m = %d : E[Psi] = %.2f GP/j | Portefeuille : %s", m_list[idx], pnl_m[idx], port_m[idx]))
end
p_s3 = plot(m_list, pnl_m ./ 1e3,
    marker=:diamond, markersize=5, lw=2, color=:darkorange, legend=false,
    xticks=m_list,
    title="Fréquence d'achat (m)"; SENS_PLOT_KW...)
xlabel!(p_s3, "Cycles de 4 h (m)")
ylabel!(p_s3, "Profit espéré (kGP/j)")

# 4. Sensibilité Profondeur kappa in [0.5x, 1.0x, 2.0x]
kappa_mults = [0.5, 1.0, 2.0]
pnl_kappa = zeros(Float64, length(kappa_mults))
port_kappa = Vector{String}(undef, length(kappa_mults))
Threads.@threads for idx in eachindex(kappa_mults)
    km = kappa_mults[idx]
    sub_kappa = [clamp(item.kappa * km, 0.005, 0.20) for item in F2P_ITEMS_100]
    res_kp = solve_lshaped(
        c_buy, I0, L, sub_kappa,
        r_high, r_low, V_high, V_low, prob;
        mode = :singlecut, lambda = 0.0, tol = 1e-5, parallel = false
    )
    pnl_kappa[idx] = res_kp.obj_val
    chosen_kp = findall(res_kp.z .== 1)
    port_kappa[idx] = join([@sprintf("%s (%d)", F2P_ITEMS_100[i].name, res_kp.x[i]) for i in chosen_kp], ", ")
end
for idx in eachindex(kappa_mults)
    println(@sprintf("  Profondeur kappa x %.1f : E[Psi] = %.2f GP/j | Portefeuille : %s",
        kappa_mults[idx], pnl_kappa[idx], port_kappa[idx]))
end
p_s4 = plot(kappa_mults, pnl_kappa ./ 1e3,
    marker=:utriangle, markersize=5, lw=2, color=:purple, legend=false,
    xticks=([0.5, 1.0, 1.5, 2.0], ["0,5", "1,0", "1,5", "2,0"]),
    title="Profondeur (κ)"; SENS_PLOT_KW...)
xlabel!(p_s4, "Multiplicateur de κ")
ylabel!(p_s4, "Profit espéré (kGP/j)")

# Assemblage Figure 6 (2x2 panels)
p6 = plot(p_s1, p_s2, p_s3, p_s4, layout=(2, 2), size=(760, 580))
savefig(p6, "results/figures/fig6_sensitivity_4panels.pdf")
println("✓ Figure 6 (2x2) générée dans results/figures/fig6_sensitivity_4panels.pdf")

# 5. Sensibilité complémentaire au pas de cotation minimal (+1 GP sur le prix d'achat c_buy)
let c_tick = c_buy .+ 1
    res_tick_10m = solve_lshaped(c_tick, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode=:singlecut, B = 10_000_000, lambda = 0.0, tol = 1e-5, parallel = true)
    res_tick_05m = solve_lshaped(c_tick, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode=:singlecut, B = 500_000, lambda = 0.0, tol = 1e-5, parallel = true)
    port_tick_10m = join([@sprintf("%s (%d)", F2P_ITEMS_100[i].name, res_tick_10m.x[i]) for i in findall(res_tick_10m.z .== 1)], ", ")
    println(@sprintf("✓ Sensibilité friction +1 tick (c_buy + 1 GP) : B=10M -> RP = %.2f GP/j (%s) | B=0.5M -> RP = %.2f GP/j (ROI = %.2f %%/j)",
        res_tick_10m.obj_val, port_tick_10m, res_tick_05m.obj_val, 100.0 * res_tick_05m.obj_val / 500_000))
end

# 6. Sensibilité aux paramètres postulés (delta_rate, gamma, q_short)
println("\n--- Sensibilité aux paramètres postulés (delta_rate, gamma, q_short ; B = 10M, K = 3) ---")
calib_grid = [
    ("Référence (0,03 ; 0,70 ; 0,05)", 0.03, 0.70, 0.05),
    ("delta_rate = 0,01",              0.01, 0.70, 0.05),
    ("delta_rate = 0,05",              0.05, 0.70, 0.05),
    ("gamma = 0,00 (sans cible cash)", 0.03, 0.00, 0.05),
    ("gamma = 0,90",                   0.03, 0.90, 0.05),
    ("q_short = 0,01",                 0.03, 0.70, 0.01),
    ("q_short = 0,15",                 0.03, 0.70, 0.15),
]
calib_res = Vector{Any}(undef, length(calib_grid))
Threads.@threads for idx in eachindex(calib_grid)
    lbl, dr, gm, qs = calib_grid[idx]
    rp_c = solve_lshaped(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob;
        mode=:singlecut, delta_hold_rate=dr, gamma=gm, q_short=qs, tol=1e-5, parallel=false)
    ev_c = solve_extensive_smilp(c_buy, I0, L, kappa, mean_rh_static, mean_rl_static, mean_Vh_static, mean_Vl_static, [1.0];
        delta_hold_rate=dr, gamma=gm, q_short=qs)
    eev_c = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob;
        delta_hold_rate=dr, gamma=gm, q_short=qs, fixed_first_stage=(ev_c.z, ev_c.x))
    p_str = join([@sprintf("%s (%d)", F2P_ITEMS_100[i].name, rp_c.x[i]) for i in findall(rp_c.z .== 1)], ", ")
    calib_res[idx] = (lbl=lbl, rp=rp_c.obj_val, eev=eev_c.obj_val, vss=rp_c.obj_val - eev_c.obj_val, port=p_str)
end
for r in calib_res
    println(@sprintf("  %-32s | RP = %9.0f GP | EEV = %9.0f GP | VSS = %6.0f GP | %s",
        r.lbl, r.rp, r.eev, r.vss, r.port))
end

println("\nÉtape 06 terminée avec succès !")
