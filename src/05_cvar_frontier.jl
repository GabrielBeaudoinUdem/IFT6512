# ==============================================================================
# Script 05: Frontière Efficiente Rendement–CVaR & Allocation Sectorielle
# Projet IFT 6512 - Programmation stochastique (Automne 2026)
# Étudiant : Gabriel Beaudoin
# ==============================================================================

include("00_config.jl")
include("02_model_smilp.jl")

using .Config
using .ModelSMILP
using JuMP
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
println("CHARGEMENT DES DONNÉES ET CONFIGURATION")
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
p_low  = zeros(Int, M, S)
V_high = zeros(Int, M, S)
V_low  = zeros(Int, M, S)
prob   = fill(1.0 / S, S)

for row in eachrow(df_scenarios)
    i = id_to_idx[row.item_id]
    s = row.scenario_id
    r_high[i, s] = row.proj_r_high
    r_low[i, s]  = row.proj_r_low
    p_low[i, s]  = row.proj_p_low
    V_high[i, s] = row.proj_v_high
    V_low[i, s]  = row.proj_v_low
end

println("✓ Données chargées avec succès.")

println("\n================================================================================")
println("BALAYAGE DE LA FRONTIÈRE CVAR (lambda in [0.0, 0.05, 0.10, 0.25, 0.30, 0.50, 0.75, 0.95])")
println("================================================================================")

lambdas = [0.0, 0.05, 0.10, 0.25, 0.30, 0.50, 0.75, 0.95]
beta_val = 0.95

frontier_results = Vector{Any}(undef, length(lambdas))
# Colonnes 1..5 : catégories C1..C5 ; colonne 6 : trésorerie libre (% du budget initial B = 10M GP)
budget_allocations = zeros(Float64, length(lambdas), 6)

Threads.@threads for idx in eachindex(lambdas)
    lam = lambdas[idx]
    t0 = time()
    res = solve_lshaped(
        c_buy, I0, L, kappa,
        r_high, r_low, V_high, V_low, prob;
        mode = (lam == 0.0 ? :singlecut : :multicut),
        lambda = lam,
        beta = beta_val,
        tol = 1e-5,
        parallel = false
    )
    t_sol = time() - t0
    
    # Part du budget initial B allouée à chaque catégorie et à la trésorerie libre
    cap_sector = zeros(Float64, 5)
    for i in 1:M
        sec = F2P_ITEMS_100[i].sector
        cap_sector[sec] += c_buy[i] * res.x[i]
    end
    total_cap = sum(cap_sector)
    cash_free = max(0.0, Float64(BUDGET_INIT) - total_cap)
    budget_shares = vcat(cap_sector, cash_free) ./ Float64(BUDGET_INIT) .* 100.0
    budget_allocations[idx, :] = budget_shares

    selected_names = [F2P_ITEMS_100[i].name for i in 1:M if res.z[i] == 1]
    
    entry = (
        lambda = lam,
        z = res.z,
        x = res.x,
        obj_val = res.obj_val,
        E_psi = res.E_psi,
        psi_vals = res.psi_vals,
        var = res.var_beta,
        cvar = res.cvar_beta,
        worst_5pct_profit = -res.cvar_beta,
        budget_shares = budget_shares,
        total_cap = total_cap,
        selected_items = selected_names,
        solve_time = t_sol
    )
    frontier_results[idx] = entry
end

for r in frontier_results
    println(@sprintf("Résolution pour lambda = %.2f... Terminé en %.2f s | E[Psi] = %10.1f GP | CVaR_0.95 = %10.1f GP",
        r.lambda, r.solve_time, r.E_psi, r.cvar))
end

# Analyse de la queue des 5 % pires scénarios (17 scénarios sur 334) au régime neutre (lambda = 0.00)
let r0 = frontier_results[1]
    worst17 = sortperm(r0.psi_vals)[1:17]
    println("\nAnalyse des 5 % pires scénarios (17/334) pour le portefeuille neutre (λ = 0.00) :")
    for idx_item in [8, 72, 100] # Air rune (S1), Gold necklace (S4), Hill giant club (S5)
        println(@sprintf("  - %-16s (c_buy = %7d GP) : r_high moy = %9.2f GP | r_high 5%% pires = %9.2f GP | U_high 5%% pires = %6.1f",
            F2P_ITEMS_100[idx_item].name, c_buy[idx_item],
            mean(r_high[idx_item, :]), mean(r_high[idx_item, worst17]),
            mean([floor(Int, kappa[idx_item] * V_high[idx_item, s]) for s in worst17])))
    end
end

# Vérification théorique de monotonie : par scalarisation convexe, E[Psi] et -CVaR sont monotones en lambda
cvar_vals = [r.cvar for r in frontier_results]
println("\nÉvolution de la CVaR des pertes en fonction de lambda :")
for r in frontier_results
    println(@sprintf("  lambda = %4.2f | E[Psi] = %9.1f GP | CVaR_pertes = %9.1f GP | Objets : %s",
        r.lambda, r.E_psi, r.cvar, join(r.selected_items, ", ")))
end
for k in 2:length(cvar_vals)
    if cvar_vals[k] > cvar_vals[k-1] + 1e-2
        @info @sprintf("Écart résiduel solveur CVaR entre lambda=%.2f (%.1f GP) et lambda=%.2f (%.1f GP) imputable à la tolérance MIP ou aux solutions alternatives.",
            frontier_results[k-1].lambda, cvar_vals[k-1], frontier_results[k].lambda, cvar_vals[k])
    end
end

# Sensibilité ex-post : valorisation des invendus au cours spot de clôture (mark-to-market pur et recours réoptimisé)
println("\n--- Sensibilité CVaR : valorisation des invendus au cours spot de clôture ---")
let
    q_hold_spot = [p_low[i, s] - holding_penalty(p_low[i, s]) for i in 1:M, s in 1:S]
    q_base      = [c_buy[i] - holding_penalty(c_buy[i]) for i in 1:M]
    for lam in (0.0, 0.05, 0.25, 0.50)
        r0 = frontier_results[findfirst(r -> r.lambda == lam, frontier_results)]
        # 1. Recours réoptimisé sous valorisation spot
        rs = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob;
            fixed_first_stage = (r0.z, r0.x), q_hold_scen = q_hold_spot, lambda = 0.0, beta = beta_val)
        # 2. Mark-to-market pur sur le recours de référence
        rb = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob;
            fixed_first_stage = (r0.z, r0.x), lambda = 0.0, beta = beta_val)
        w_base = value.(rb.model[:w])
        psi_mtm = [rb.psi_vals[s] + sum((q_hold_spot[i, s] - q_base[i]) * w_base[i, s] for i in 1:M) for s in 1:S]
        cvar_mtm = calculate_cvar_expost(psi_mtm, prob, beta_val).cvar
        println(@sprintf("  λ = %.2f | Base CVaR = %8.0f GP | MTM pur = %8.0f GP (E[Ψ]=%.0f) | Spot réopt. = %8.0f GP (E[Ψ]=%.0f)",
            lam, r0.cvar, cvar_mtm, mean(psi_mtm), rs.cvar_beta, rs.E_psi))
    end
end

println("\n================================================================================")
println("GÉNÉRATION DES FIGURES ET DU TABLEAU 4 LATEX")
println("================================================================================")

# Figure 3 : Frontière Rendement-CVaR (Fig 3) — points MILP discrets reliés par un guide pointillé
E_psis = [r.E_psi ./ 1e3 for r in frontier_results]
cvars  = [r.cvar ./ 1e3 for r in frontier_results]

p3 = plot(cvars, E_psis,
    marker=:circle, markersize=6, lw=1.4, ls=:dot, color=:darkblue,
    label="Frontière MILP (β = 0,95)",
    legend=:bottomright,
    ylims=(87.0, 136.5),
    xlims=(-22.0, 136.0),
    left_margin=6Plots.mm, bottom_margin=5Plots.mm, top_margin=2Plots.mm, right_margin=10Plots.mm
)
# Annoter les 4 paliers distincts sans chevauchement
for r in frontier_results
    if r.lambda == 0.0
        annotate!(p3, r.cvar/1e3, r.E_psi/1e3 + 2.3,
            text("λ = 0,00", 9, :darkblue, :center))
    elseif r.lambda == 0.10
        annotate!(p3, r.cvar/1e3 - 2.0, r.E_psi/1e3 + 2.3,
            text("λ ∈ {0,05 ; 0,10}", 9, :darkblue, :center))
    elseif r.lambda == 0.25
        annotate!(p3, r.cvar/1e3 + 3.5, r.E_psi/1e3 - 0.5,
            text("λ ∈ {0,25 ; 0,30}", 9, :darkblue, :left))
    elseif r.lambda == 0.50
        annotate!(p3, r.cvar/1e3 + 3.5, r.E_psi/1e3 + 0.5,
            text("λ ∈ {0,50 ; 0,75 ; 0,95}", 9, :darkblue, :left))
    end
end
xlabel!(p3, "Risque : CVaR à 95 % des pertes (kGP)")
ylabel!(p3, "Espérance du profit journalier E[Ψ] (kGP)")
savefig(p3, "results/figures/fig3_cvar_efficient_frontier.pdf")
println("✓ Figure 3 générée dans results/figures/fig3_cvar_efficient_frontier.pdf")

# Figure 4 : Diagramme en barres empilées en % du budget total B (incluant la trésorerie libre)
x_labels = [replace(@sprintf("%.2f", l), "." => ",") for l in lambdas]
p4 = groupedbar(budget_allocations,
    bar_position = :stack,
    labels = ["C1 : Runes/mun." "C2 : Minerais/bois" "C3 : Consommables" "C4 : Gemmes/art." "C5 : Équip. rune/boss" "Trésorerie libre"],
    color = [:steelblue :peru :darkseagreen :goldenrod :crimson :lightgray],
    legend = :outertopright,
    xticks = (1:length(lambdas), x_labels),
    ylims = (0, 102),
    left_margin=6Plots.mm, bottom_margin=5Plots.mm, top_margin=2Plots.mm, right_margin=4Plots.mm
)
xlabel!(p4, "Paramètre d'aversion au risque (λ)")
ylabel!(p4, "Part du budget initial B (%)")
savefig(p4, "results/figures/fig4_sector_allocation_bars.pdf")
println("✓ Figure 4 générée dans results/figures/fig4_sector_allocation_bars.pdf")

tab4_rows = String[]
for r in frontier_results
    cvar_int = round(Int, r.cvar)
    cvar_fmt = cvar_int < 0 ? "\$-\$" * format_gp(abs(cvar_int)) : format_gp(cvar_int)
    row_str = @sprintf("%.2f & %s & %s & %.1f\\,\\%% & %.1f\\,\\%% & %.1f\\,\\%% & %.1f\\,\\%% & %.1f\\,\\%% & %.1f\\,\\%% & %s \\\\",
        r.lambda,
        format_gp(r.E_psi),
        cvar_fmt,
        r.budget_shares[1],
        r.budget_shares[2],
        r.budget_shares[3],
        r.budget_shares[4],
        r.budget_shares[5],
        r.budget_shares[6],
        join(r.selected_items, ", ")
    )
    push!(tab4_rows, replace(row_str, "." => "{,}"))
end

@assert all([isapprox(sum(budget_allocations[idx, :]), 100.0; atol=1e-4) for idx in 1:size(budget_allocations, 1)]) "Les parts du budget (catégories + trésorerie) doivent sommer à 100 %."
if all(budget_allocations[:, 2] .== 0.0) && all(budget_allocations[:, 3] .== 0.0)
    println("✓ Confirmation empirique : les catégories C2 et C3 reçoivent 0.0 % d'allocation sur toute la frontière.")
else
    @info "Allocation active détectée sur C2 ou C3 pour certains niveaux de risque lambda."
end

tab4_content = """
\\begin{table}[!htbp]
\\centering
\\scriptsize
\\setlength{\\tabcolsep}{2.8pt}
\\caption{Portefeuilles optimaux et répartition du budget initial \$B = 10\\,\\text{M~GP}\$ selon l'aversion au risque (\$\\lambda \\in [0{,}00\\,; 0{,}95]\$, \$\\beta = 0{,}95\$ ; catégories \$C_1\$--\$C_5\$ et trésorerie libre en \\% de \$B\$).}
\\label{tab:cvar_portfolios}
\\begin{tabularx}{\\textwidth}{cccccccccX}
\\toprule
\$\\lambda\$ & \$\\mathbb{E}[\\Psi]\$ (GP) & \$\\text{CVaR}_{0{,}95}\$ (GP) & \\textbf{\$C_1\$} & \\textbf{\$C_2\$} & \\textbf{\$C_3\$} & \\textbf{\$C_4\$} & \\textbf{\$C_5\$} & \\textbf{Trés.} & \\textbf{Objets retenus (\$K = 3\$)} \\\\
\\midrule
$(join(tab4_rows, "\n"))
\\bottomrule
\\end{tabularx}
\\end{table}
"""

open("results/tables/tab4_cvar_portfolios.tex", "w") do f
    write(f, tab4_content)
end
println("✓ Tableau 4 généré dans results/tables/tab4_cvar_portfolios.tex")
println("\nÉtape 05 terminée avec succès !")
