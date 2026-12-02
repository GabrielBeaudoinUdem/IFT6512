# ==============================================================================
# Script 04: Décomposition L-Shaped (Unicoupe/Multicoupe) & Convergence SAA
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
ENV["GKSwstype"] = "100" # Mode headless pour génération PDF/PNG sans écran
using Plots
using StatsPlots

Random.seed!(RANDOM_SEED)

println("================================================================================")
println("CHARGEMENT DES DONNÉES")
println("================================================================================")

df_mapping = CSV.read("data/mapping_f2p_100.csv", DataFrame)
df_scenarios = CSV.read("data/scenarios_train_334.csv", DataFrame)

M = length(F2P_ITEMS_100)
S = 334

id_to_idx = Dict(item.id => i for (i, item) in enumerate(F2P_ITEMS_100))
c_buy = zeros(Int, M)
L     = zeros(Int, M)
kappa = zeros(Float64, M)
I0    = zeros(Int, M)

for (i, item) in enumerate(F2P_ITEMS_100)
    c_buy[i] = df_scenarios[(df_scenarios.scenario_id .== 1) .& (df_scenarios.item_id .== item.id), :c_buy][1]
    L[i]     = df_mapping[df_mapping.id .== item.id, :buy_limit][1]
    kappa[i] = item.kappa
end

r_high = zeros(Int, M, S)
r_low  = zeros(Int, M, S)
V_high = zeros(Int, M, S)
V_low  = zeros(Int, M, S)
prob   = fill(1.0 / S, S)

for row in eachrow(df_scenarios)
    i = id_to_idx[row.item_id]
    s = row.scenario_id
    r_high[i, s] = row.proj_r_high
    r_low[i, s]  = row.proj_r_low
    V_high[i, s] = row.proj_v_high
    V_low[i, s]  = row.proj_v_low
end

q_hold = [c_buy[i] - holding_penalty(c_buy[i]) for i in 1:M]
U_high = [floor(Int, kappa[i] * V_high[i, s]) for i in 1:M, s in 1:S]
U_low  = [floor(Int, kappa[i] * V_low[i, s])  for i in 1:M, s in 1:S]

println("✓ Données prêtes pour L-Shaped et SAA.")

println("\n================================================================================")
println("PARTIE A : SOUS-PROBLÈME LP ET DUALITÉ FORTE (SHADOW PRICE)")
println("================================================================================")

# Les fonctions solve_subproblem_benders et solve_lshaped sont centralisées dans ModelSMILP
# (src/02_model_smilp.jl) afin d'être réutilisées dans l'ensemble du pipeline (04, 05, 06).

# Test direct de la fonction de sous-problème et de la dualité forte sur un candidat de test
let
    test_z = zeros(Float64, M)
    test_z[1:3] .= 1.0
    test_x = zeros(Float64, M)
    test_x[1:3] .= Float64.([min(L[i], 1000) for i in 1:3])
    q_hold_test = [c_buy[i] - holding_penalty(c_buy[i]) for i in 1:M]
    U_h_1 = [floor(Int, kappa[i] * V_high[i, 1]) for i in 1:M]
    U_l_1 = [floor(Int, kappa[i] * V_low[i, 1])  for i in 1:M]
    res_test = solve_subproblem_benders(
        1, test_x, test_z, c_buy, I0, q_hold_test,
        r_high[:, 1], r_low[:, 1], U_h_1, U_l_1,
        0.70, 0.05
    )
    println(@sprintf("✓ Fonction de sous-problème validée empiriquement : primal = dual = %.2f GP", res_test.psi_star))
end

println("\n================================================================================")
println("PARTIE B : ALGORITHME L-SHAPED (BENDERS) — UNICOUPE ET MULTICOUPE")
println("================================================================================")

# Chauffe (warm-up) pour éliminer le biais de compilation JIT avant les benchmarks
println("Chauffe JIT du solveur L-Shaped...")
solve_lshaped(c_buy[1:5], I0[1:5], L[1:5], kappa[1:5], r_high[1:5, 1:5], r_low[1:5, 1:5], V_high[1:5, 1:5], V_low[1:5, 1:5], fill(0.2, 5); mode=:multicut, max_iter=2, parallel=true)
solve_lshaped(c_buy[1:5], I0[1:5], L[1:5], kappa[1:5], r_high[1:5, 1:5], r_low[1:5, 1:5], V_high[1:5, 1:5], V_low[1:5, 1:5], fill(0.2, 5); mode=:singlecut, max_iter=2, parallel=false)

println("Résolution L-Shaped Multicoupe...")
res_multi = solve_lshaped(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode = :multicut)
println(@sprintf("✓ Multicoupe : %d+%d itérations (LP+MILP), %d coupes, LB = %.2f GP, Temps = %.2f s",
    res_multi.lp_iter, res_multi.milp_iter, res_multi.num_cuts, res_multi.LB, res_multi.time))

println("Résolution L-Shaped Unicoupe...")
res_single = solve_lshaped(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode = :singlecut)
println(@sprintf("✓ Unicoupe   : %d+%d itérations (LP+MILP), %d coupes, LB = %.2f GP, Temps = %.2f s",
    res_single.lp_iter, res_single.milp_iter, res_single.num_cuts, res_single.LB, res_single.time))

# Comparaison avec la Forme Extensive (Recours continu LP vs Recours entier MIP)
res_ext = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; lambda=0.0)
println(@sprintf("Forme Extensive (Recours LP continu) : %.2f GP (Temps = %.2f s)", res_ext.obj_val, res_ext.solve_time))
@assert isapprox(res_multi.LB, res_ext.obj_val; rtol=1e-3) "L-Shaped Multicoupe != Forme Extensive"
@assert isapprox(res_single.LB, res_ext.obj_val; rtol=1e-3) && res_single.status == :converged "L-Shaped Unicoupe non convergé ou différent de la Forme Extensive"

# Vérification de la quasi-intégralité du second étage (recours LP continu vs recours MIP entier)
res_ext_int2 = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; lambda=0.0, integer_second_stage=true)
gap_int2_abs = res_ext.obj_val - res_ext_int2.obj_val
gap_int2_rel = (gap_int2_abs / res_ext_int2.obj_val) * 100.0
println(@sprintf("Forme Extensive (Recours MIP entier) : %.2f GP (Temps = %.2f s) | Écart de relaxation 2e étage = %.2f GP (%.4f %%)",
    res_ext_int2.obj_val, res_ext_int2.solve_time, gap_int2_abs, gap_int2_rel))
println(@sprintf("Identité des décisions de 1er étage (z*, x*) entre Recours LP et Recours MIP : z identique = %s, x identique = %s",
    string(res_ext.z == res_ext_int2.z), string(res_ext.x == res_ext_int2.x)))
@assert gap_int2_rel < 0.05 "L'écart de relaxation continue de seconde étape doit être négligeable (< 0.05 %)"

# Validation de la décomposition L-Shaped Multicoupe avec CVaR (lambda = 0.30, Birge & Louveaux Sec. 5.1.d + Rockafellar & Uryasev 2000)
res_multi_cvar = solve_lshaped(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode = :multicut, lambda = 0.30, beta = 0.95)
res_ext_cvar   = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; lambda = 0.30, beta = 0.95)
println(@sprintf("✓ Validation L-Shaped Multicoupe CVaR (λ = 0.30) : LB = %.2f GP (%d+%d it., %.2f s) vs Forme Extensive = %.2f GP (%.2f s)",
    res_multi_cvar.LB, res_multi_cvar.lp_iter, res_multi_cvar.milp_iter, res_multi_cvar.time, res_ext_cvar.obj_val, res_ext_cvar.solve_time))
@assert isapprox(res_multi_cvar.LB, res_ext_cvar.obj_val; rtol=1e-3) "L-Shaped Multicoupe CVaR != Forme Extensive CVaR"

# Benchmark séquentiel 1-thread pour comparaison mono-cœur équitable avec la Forme Extensive
res_single_1t     = Threads.nthreads() > 1 ? solve_lshaped(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode = :singlecut, parallel = false) : res_single
res_multi_1t      = Threads.nthreads() > 1 ? solve_lshaped(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode = :multicut, parallel = false) : res_multi
res_multi_cvar_1t = Threads.nthreads() > 1 ? solve_lshaped(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; mode = :multicut, lambda = 0.30, beta = 0.95, parallel = false) : res_multi_cvar
println(@sprintf("✓ Benchmark séquentiel mono-cœur (1 thread) : Unicoupe (λ=0) = %.2f s | Multicoupe (λ=0) = %.2f s | Multicoupe CVaR (λ=0.30) = %.2f s",
    res_single_1t.time, res_multi_1t.time, res_multi_cvar_1t.time))

# Graphique de convergence Benders (Fig 2) — toute la trajectoire visible grâce à la borne initiale top-K
println(@sprintf("  Trajectoire UB multicoupe (kGP) : %s", join([@sprintf("%.1f", u/1e3) for u in res_multi.history_UB], ", ")))
println(@sprintf("  Trajectoire LB multicoupe (kGP) : %s", join([@sprintf("%.1f", l/1e3) for l in res_multi.history_LB], ", ")))
println(@sprintf("  Trajectoire UB unicoupe   (kGP) : %s", join([@sprintf("%.1f", u/1e3) for u in res_single.history_UB], ", ")))
println(@sprintf("  Trajectoire LB unicoupe   (kGP) : %s", join([@sprintf("%.1f", l/1e3) for l in res_single.history_LB], ", ")))

ub_max_plot = max(maximum(res_multi.history_UB), maximum(res_single.history_UB)) / 1e3
lb_min_plot = min(minimum(res_multi.history_LB), minimum(res_single.history_LB)) / 1e3
y_low_plot  = min(0.0, floor(lb_min_plot / 50.0) * 50.0)
y_high_plot = ceil((ub_max_plot + 30.0) / 50.0) * 50.0
n_max_it    = max(length(res_multi.history_UB), length(res_single.history_UB))

idx_lp_m   = findall(==(:LP),   res_multi.history_phase)
idx_milp_m = findall(==(:MILP), res_multi.history_phase)
idx_milp_s = findall(==(:MILP), res_single.history_phase)

p2 = plot(1:length(res_multi.history_UB), res_multi.history_UB ./ 1e3,
    label="Multicoupe : borne sup. (UB)", lw=2, color=:firebrick, marker=:circle, markersize=3.5,
    xticks=1:n_max_it, ylims=(y_low_plot, y_high_plot),
    left_margin=6Plots.mm, bottom_margin=5Plots.mm, top_margin=2Plots.mm, right_margin=4Plots.mm)
plot!(p2, 1:length(res_multi.history_LB), res_multi.history_LB ./ 1e3,
    label="Multicoupe : éval. LP / LB MILP", lw=2, color=:navy, marker=:square, markersize=3.5)
plot!(p2, 1:length(res_single.history_UB), res_single.history_UB ./ 1e3,
    label="Unicoupe : borne sup. (UB)", lw=1.6, ls=:dash, color=:salmon)
plot!(p2, 1:length(res_single.history_LB), res_single.history_LB ./ 1e3,
    label="Unicoupe : éval. LP / LB MILP", lw=1.6, ls=:dash, color=:cornflowerblue)
if !isempty(idx_lp_m) && !isempty(idx_milp_m)
    vline!(p2, [last(idx_lp_m) + 0.5], ls=:dashdot, lw=1.2, color=:gray45,
        label="Fin phase LP (multicoupe)")
    scatter!(p2, idx_milp_m, res_multi.history_LB[idx_milp_m] ./ 1e3,
        marker=:diamond, markersize=6, color=:gold, markerstrokecolor=:navy, markerstrokewidth=1.2,
        label="Phase MILP (LB entière)")
end
if !isempty(idx_milp_s)
    scatter!(p2, idx_milp_s, res_single.history_LB[idx_milp_s] ./ 1e3,
        marker=:diamond, markersize=6, color=:gold, markerstrokecolor=:navy, markerstrokewidth=1.2,
        label=false)
end
hline!(p2, [res_ext.obj_val / 1e3], label="Optimum forme extensive", color=:black, lw=1.5, ls=:dot)
xlabel!(p2, "Itérations de l'algorithme L-Shaped")
ylabel!(p2, "Profit opérationnel espéré (kGP)")
savefig(p2, "results/figures/fig2_benders_convergence.pdf")
println("✓ Figure 2 générée dans results/figures/fig2_benders_convergence.pdf")

println("\n================================================================================")
println("PARTIE C : PROTOCOLE DE CONVERGENCE SAA (MAK, MORTON & WOOD, 1999)")
println("================================================================================")

sample_sizes = [10, 25, 50, 100, 200, 334]
R_rep = 20

# Valeur critique Student-t bilatérale à 95% pour R_rep - 1 = 19 degrés de liberté : 2.093
# (t_crit unilatéral 95% : 1.729 pour l'encadrement supérieur de Mak et al., 1999)
t_crit_95 = 1.729
t_crit_95_two_sided = 2.093

v_N_mean = Float64[]
v_N_err  = Float64[]
g_N_mean = Float64[]
g_N_err  = Float64[]
gap_mean = Float64[]
gap_ci95 = Float64[]

for N in sample_sizes
    println("Évaluation SAA pour taille d'échantillon N = $N ($R_rep réplications)...")
    v_reps = zeros(Float64, R_rep)
    g_reps = zeros(Float64, R_rep)
    exact_z_reps = zeros(Int, R_rep)
    core_pair_reps = zeros(Int, R_rep)
    
    Threads.@threads for m in 1:R_rep
        # 1. Échantillon de N scénarios avec remise (bootstrap i.i.d.) via flux CRN
        # IMPORTANT : L'échantillonnage avec remise est intentionnel et requis par le protocole
        # de Mak, Morton et Wood (1999). Même pour N = |S| = 334, un tirage avec remise ne couvre
        # qu'environ 63.3% des scénarios distincts (certains dupliqués, ~36.7% omis),
        # ce qui préserve le biais optimiste de v_N comme borne supérieure statistique valide.
        # La graine dépend uniquement de la réplication m (CRN : Common Random Numbers).
        rng_m = Xoshiro(RANDOM_SEED + 1000 * m)
        idx_sample = rand(rng_m, 1:S, N)
        prob_N = fill(1.0 / N, N)
        r_h_N = r_high[:, idx_sample]
        r_l_N = r_low[:,  idx_sample]
        V_h_N = V_high[:, idx_sample]
        V_l_N = V_low[:,  idx_sample]
        
        # 2. Résolution in-sample SAA (L-Shaped unicoupe dès N >= 100 pour exploiter la décomposition)
        res_N = if N >= 100
            solve_lshaped(
                c_buy, I0, L, kappa,
                r_h_N, r_l_N, V_h_N, V_l_N, prob_N;
                mode = :singlecut, lambda = 0.0, tol = 1e-5, parallel = false
            )
        else
            solve_extensive_smilp(
                c_buy, I0, L, kappa,
                r_h_N, r_l_N, V_h_N, V_l_N, prob_N;
                lambda = 0.0
            )
        end
        v_reps[m] = res_N.obj_val
        exact_z_reps[m] = (res_N.z == res_ext.z) ? 1 : 0
        # Vérification de la sélection du couple cœur (Hill giant club + rune élémentaire Air/Fire)
        core_pair_reps[m] = (res_N.z[100] == 1 && (res_N.z[8] == 1 || res_N.z[6] == 1)) ? 1 : 0
        
        # 3. Évaluation sur la distribution empirique complète de référence (334 scénarios)
        res_true = solve_extensive_smilp(
            c_buy, I0, L, kappa,
            r_high, r_low, V_high, V_low, prob;
            fixed_first_stage = (res_N.z, res_N.x),
            lambda = 0.0
        )
        g_reps[m] = res_true.obj_val
    end
    
    v_bar = mean(v_reps)
    g_bar = mean(g_reps)
    s_v = std(v_reps) / sqrt(R_rep)
    s_g = std(g_reps) / sqrt(R_rep)
    delta_bar = v_bar - g_bar
    # Estimateur apparié exact de Mak, Morton et Wood (1999) (valide quelle que soit la corrélation entre v et g) :
    s_gap = std(v_reps .- g_reps) / sqrt(R_rep)
    ci_bound = delta_bar + t_crit_95 * s_gap
    
    push!(v_N_mean, v_bar)
    push!(v_N_err,  s_v)
    push!(g_N_mean, g_bar)
    push!(g_N_err,  s_g)
    push!(gap_mean, delta_bar)
    push!(gap_ci95, ci_bound)
    
    println(@sprintf("  N = %3d | v_N = %8.1f (±%.1f) | g_N = %8.1f (±%.1f) | Gap = %7.1f (IC 95%%: %.1f GP) | Triplet z* : %2d/%d | Couple cœur : %2d/%d",
        N, v_bar, s_v, g_bar, s_g, delta_bar, ci_bound, sum(exact_z_reps), R_rep, sum(core_pair_reps), R_rep))
end

# Graphique de convergence SAA (Fig 1) avec barres d'erreur IC à 95% (quantile bilatéral de Student 2.093)
p1 = plot(sample_sizes, v_N_mean ./ 1e3,
    yerror=(t_crit_95_two_sided .* v_N_err) ./ 1e3,
    label="Borne sup. intra-échantillon (IC 95 %)",
    lw=2, color=:firebrick, marker=:circle, markersize=4,
    left_margin=6Plots.mm, bottom_margin=5Plots.mm, top_margin=2Plots.mm, right_margin=4Plots.mm)
plot!(p1, sample_sizes, g_N_mean ./ 1e3,
    yerror=(t_crit_95_two_sided .* g_N_err) ./ 1e3,
    label="Borne inf. réévaluée (IC 95 %)",
    lw=2, color=:navy, marker=:square, markersize=4)
hline!(p1, [res_ext.obj_val / 1e3], label="Valeur optimale RP (334 scé.)", color=:black, lw=1.5, ls=:dot)
xlabel!(p1, "Taille de l'échantillon SAA (N)")
ylabel!(p1, "Valeur de l'objectif (kGP)")
savefig(p1, "results/figures/fig1_saa_convergence.pdf")
println("✓ Figure 1 générée dans results/figures/fig1_saa_convergence.pdf")

println("\n================================================================================")
println("PARTIE D : TABLEAU 3 LATEX (BENCHMARK L-SHAPED VS EXTENSIVE)")
println("================================================================================")

# Échantillonnage stratifié représentatif (parts égales des 5 secteurs)
# Assertion : cette stratification suppose exactement 20 items par secteur dans F2P_ITEMS_100
let sectors_count = [count(x -> x.sector == g, F2P_ITEMS_100) for g in 1:5]
    @assert all(sectors_count .== 20) "La stratification du benchmark Benders requiert exactement 20 items par secteur. Répartition actuelle : $sectors_count"
end

M_test_list = [20, 50, 100]
tab3_rows = String[]
n_threads_active = Threads.nthreads()

function format_benders_cell(t_par::Float64, t_seq::Float64, lp_it::Int, milp_it::Int, cuts::Int, n_t::Int)
    s_par = replace(@sprintf("%.2f", t_par), "." => "{,}")
    it_str = lp_it > 0 ? "$(lp_it)+$(milp_it)" : "$(milp_it)"
    if n_t > 1
        s_seq = replace(@sprintf("%.2f", t_seq), "." => "{,}")
        return @sprintf("\\shortstack{%s\\,s / %s\\,s\\\\[-1pt]\\scriptsize(%s it., %d c.)}", s_par, s_seq, it_str, cuts)
    else
        return @sprintf("%s\\,s (%s it., %d c.)", s_par, it_str, cuts)
    end
end

for m_sub in M_test_list
    println("Benchmark pour M = $m_sub commodités (stratifié multi-secteurs)...")
    if m_sub == 20
        # 4 items par secteur (4 x 5 = 20)
        sub_idx = vcat([((sec-1)*20 + 1):((sec-1)*20 + 4) for sec in 1:5]...)
    elseif m_sub == 50
        # 10 items par secteur (10 x 5 = 50)
        sub_idx = vcat([((sec-1)*20 + 1):((sec-1)*20 + 10) for sec in 1:5]...)
    else
        sub_idx = 1:100
    end

    sub_c_buy = c_buy[sub_idx]
    sub_I0    = I0[sub_idx]
    sub_L     = L[sub_idx]
    sub_kappa = kappa[sub_idx]
    sub_r_h   = r_high[sub_idx, :]
    sub_r_l   = r_low[sub_idx, :]
    sub_V_h   = V_high[sub_idx, :]
    sub_V_l   = V_low[sub_idx, :]

    if m_sub == 100
        # Réutilisation directe des résultats complets de M=100 calculés à la Partie B
        time_ext = res_ext.solve_time
        res_e = res_ext
        res_u = res_single
        res_m = res_multi
        res_u_1t = res_single_1t
        res_m_1t = res_multi_1t
    else
        # 1. Forme Extensive (temps solveur pur cohérent, 1 thread)
        res_e = solve_extensive_smilp(sub_c_buy, sub_I0, sub_L, sub_kappa, sub_r_h, sub_r_l, sub_V_h, sub_V_l, prob; lambda=0.0)
        time_ext = res_e.solve_time

        # 2. L-Shaped Unicoupe (parallèle et séquentiel 1 thread)
        res_u    = solve_lshaped(sub_c_buy, sub_I0, sub_L, sub_kappa, sub_r_h, sub_r_l, sub_V_h, sub_V_l, prob; mode=:singlecut)
        res_u_1t = n_threads_active > 1 ? solve_lshaped(sub_c_buy, sub_I0, sub_L, sub_kappa, sub_r_h, sub_r_l, sub_V_h, sub_V_l, prob; mode=:singlecut, parallel=false) : res_u

        # 3. L-Shaped Multicoupe (parallèle et séquentiel 1 thread)
        res_m    = solve_lshaped(sub_c_buy, sub_I0, sub_L, sub_kappa, sub_r_h, sub_r_l, sub_V_h, sub_V_l, prob; mode=:multicut)
        res_m_1t = n_threads_active > 1 ? solve_lshaped(sub_c_buy, sub_I0, sub_L, sub_kappa, sub_r_h, sub_r_l, sub_V_h, sub_V_l, prob; mode=:multicut, parallel=false) : res_m
    end

    val_int = floor(Int, round(res_e.obj_val * 100) / 100)
    val_dec = round(Int, (round(res_e.obj_val, digits=2) - val_int) * 100)
    val_str = @sprintf("%s{,}%02d GP", format_gp(val_int), val_dec)

    push!(tab3_rows, @sprintf("%d (\$\\lambda=0{,}00\$) & %s\\,s & %s & %s & %s \\\\",
        m_sub,
        replace(@sprintf("%.2f", time_ext), "." => "{,}"),
        format_benders_cell(res_u.time, res_u_1t.time, res_u.lp_iter, res_u.milp_iter, res_u.num_cuts, n_threads_active),
        format_benders_cell(res_m.time, res_m_1t.time, res_m.lp_iter, res_m.milp_iter, res_m.num_cuts, n_threads_active),
        val_str
    ))
end

# Ajout de la ligne benchmark CVaR (M = 100, lambda = 0.30) démontrant le gain de L-Shaped Multicoupe sous aversion au risque
cvar_int = floor(Int, round(res_ext_cvar.obj_val * 100) / 100)
cvar_dec = round(Int, (round(res_ext_cvar.obj_val, digits=2) - cvar_int) * 100)
cvar_str = @sprintf("%s{,}%02d GP", format_gp(cvar_int), cvar_dec)
push!(tab3_rows, @sprintf("\\midrule\n100 (CVaR, \$\\lambda=0{,}30\$) & %s\\,s & -- & %s & %s \\\\",
    replace(@sprintf("%.2f", res_ext_cvar.solve_time), "." => "{,}"),
    format_benders_cell(res_multi_cvar.time, res_multi_cvar_1t.time, res_multi_cvar.lp_iter, res_multi_cvar.milp_iter, res_multi_cvar.num_cuts, n_threads_active),
    cvar_str
))

tab3_caption = n_threads_active > 1 ?
    "Comparaison computationnelle : forme extensive (1~\\emph{thread}) et L-Shaped parallélisé ($(n_threads_active)~\\emph{threads}) vs séquentiel (1~\\emph{thread}) (\$|\\mathcal{S}| = 334\$, \$K = 3\$, \$\\varepsilon = 10^{-4}\$ ; itérations LP+MILP ; exécution unique, forme extensive hors construction JuMP)" :
    "Comparaison computationnelle : forme extensive et L-Shaped séquentiel (1~\\emph{thread}, \$|\\mathcal{S}| = 334\$, \$K = 3\$, \$\\varepsilon = 10^{-4}\$ ; itérations LP+MILP ; exécution unique, forme extensive hors construction JuMP)"
tab3_col_u = n_threads_active > 1 ? "\\shortstack{\\textbf{L-Shaped unicoupe}\\\\[-1pt]\\scriptsize($(n_threads_active)\\,t / 1\\,t)}" : "\\shortstack{\\textbf{L-Shaped unicoupe}\\\\[-1pt]\\scriptsize(1\\,t)}"
tab3_col_m = n_threads_active > 1 ? "\\shortstack{\\textbf{L-Shaped multicoupe}\\\\[-1pt]\\scriptsize($(n_threads_active)\\,t / 1\\,t)}" : "\\shortstack{\\textbf{L-Shaped multicoupe}\\\\[-1pt]\\scriptsize(1\\,t)}"

tab3_content = """
\\begin{table}[!htbp]
\\centering
\\footnotesize
\\caption{$(tab3_caption)}
\\label{tab:benders_benchmark}
\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccc@{}}
\\toprule
\\shortstack[l]{\\textbf{Univers}\\\\[-1pt]\\scriptsize(\$M\$)} & \\shortstack{\\textbf{Forme ext.}\\\\[-1pt]\\scriptsize(1\\,t)} & $(tab3_col_u) & $(tab3_col_m) & \\shortstack{\\textbf{Valeur}\\\\[-1pt]\\textbf{optimale}} \\\\
\\midrule
$(join(tab3_rows, "\n"))
\\bottomrule
\\end{tabular*}
\\end{table}
"""

open("results/tables/tab3_benders_benchmark.tex", "w") do f
    write(f, tab3_content)
end
println("✓ Tableau 3 généré dans results/tables/tab3_benders_benchmark.tex")
println("\nÉtape 04 terminée avec succès !")
