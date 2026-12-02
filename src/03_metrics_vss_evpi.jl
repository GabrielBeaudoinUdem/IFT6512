# ==============================================================================
# Script 03: Calcul des Solutions de Référence (EV, EEV, RP, WS, VSS, EVPI)
# Projet IFT 6512 - Programmation stochastique (Automne 2026)
# Étudiant : Gabriel Beaudoin
# ==============================================================================

include("00_config.jl")
include("02_model_smilp.jl")

using .Config
using .ModelSMILP
using CSV
using DataFrames
using Statistics
using Printf
using Random

Random.seed!(RANDOM_SEED)

# format_gp importée directement depuis Config

println("================================================================================")
println("CHARGEMENT DES DONNÉES ET INITIALISATION")
println("================================================================================")

df_mapping = CSV.read("data/mapping_f2p_100.csv", DataFrame)
df_scenarios = CSV.read("data/scenarios_train_334.csv", DataFrame)

M = length(F2P_ITEMS_100)
S = 334

# Récupération des vecteurs déterministes ordonnés selon F2P_ITEMS_100
id_to_idx = Dict(item.id => i for (i, item) in enumerate(F2P_ITEMS_100))
c_buy = zeros(Int, M)
L     = zeros(Int, M)
kappa = zeros(Float64, M)
I0    = zeros(Int, M) # Initialement 0 inventaire en banque

for (i, item) in enumerate(F2P_ITEMS_100)
    c_buy[i] = df_scenarios[(df_scenarios.scenario_id .== 1) .& (df_scenarios.item_id .== item.id), :c_buy][1]
    L[i]     = df_mapping[df_mapping.id .== item.id, :buy_limit][1]
    kappa[i] = item.kappa
end

# Matrices de scénarios M x S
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

println("✓ Données chargées avec succès : M = $M commodités, S = $S scénarios.")

println("\n================================================================================")
println("1. CALCUL DU PROBLÈME EN VALEUR MOYENNE (EV)")
println("================================================================================")

# Scénario moyen unique exact (prob = 1.0) sans arrondi artificiel
mean_r_high = [mean(r_high[i, :]) for i in 1:M]
mean_r_low  = [mean(r_low[i, :])  for i in 1:M]
mean_V_high = [mean(V_high[i, :]) for i in 1:M]
mean_V_low  = [mean(V_low[i, :])  for i in 1:M]

r_high_ev = reshape(mean_r_high, M, 1)
r_low_ev  = reshape(mean_r_low,  M, 1)
V_high_ev = reshape(mean_V_high, M, 1)
V_low_ev  = reshape(mean_V_low,  M, 1)
prob_ev   = [1.0]

res_ev = solve_extensive_smilp(
    c_buy, I0, L, kappa,
    r_high_ev, r_low_ev, V_high_ev, V_low_ev, prob_ev;
    lambda = 0.0
)

EV_val = res_ev.obj_val
z_ev   = res_ev.z
x_ev   = res_ev.x

println(@sprintf("Valeur optimale EV : %.2f GP (Temps : %.3f s)", EV_val, res_ev.solve_time))
println("Objets sélectionnés par la politique EV :")
for i in 1:M
    if z_ev[i] == 1
        item = F2P_ITEMS_100[i]
        println(@sprintf("  - [ID %5d] %-25s | Secteur %d | Acheté : %6d / %6d | Coût : %10s GP",
            item.id, item.name, item.sector, x_ev[i], L[i], format_gp(c_buy[i] * x_ev[i])))
    end
end

# Test d'insensibilité au risque de EV pour lambda = 0.5
res_ev_risk = solve_extensive_smilp(
    c_buy, I0, L, kappa,
    r_high_ev, r_low_ev, V_high_ev, V_low_ev, prob_ev;
    lambda = 0.5
)
@assert z_ev == res_ev_risk.z "La politique de 1er étage EV ne doit pas varier sous 1 seul scénario"
@assert x_ev == res_ev_risk.x "Les quantités EV ne doivent pas varier sous 1 seul scénario"
println("✓ Vérification d'insensibilité de EV au risque validée.")

println("\n================================================================================")
println("2. CALCUL DU RÉSULTAT ESPÉRÉ DE LA SOLUTION EV (EEV)")
println("================================================================================")

res_eev = solve_extensive_smilp(
    c_buy, I0, L, kappa,
    r_high, r_low, V_high, V_low, prob;
    fixed_first_stage = (z_ev, x_ev),
    lambda = 0.0
)

EEV_val = res_eev.obj_val
println(@sprintf("Valeur optimale EEV : %.2f GP (Temps : %.3f s)", EEV_val, res_eev.solve_time))

println("\n================================================================================")
println("3. CALCUL DU PROBLÈME DE RECOURS (RP)")
println("================================================================================")

res_rp = solve_extensive_smilp(
    c_buy, I0, L, kappa,
    r_high, r_low, V_high, V_low, prob;
    lambda = 0.0
)

RP_val = res_rp.obj_val
z_rp   = res_rp.z
x_rp   = res_rp.x

println(@sprintf("Valeur optimale RP  : %.2f GP (Temps : %.3f s)", RP_val, res_rp.solve_time))
println("Objets sélectionnés par la politique RP :")
for i in 1:M
    if z_rp[i] == 1
        item = F2P_ITEMS_100[i]
        println(@sprintf("  - [ID %5d] %-25s | Secteur %d | Acheté : %6d / %6d | Coût : %10s GP",
            item.id, item.name, item.sector, x_rp[i], L[i], format_gp(c_buy[i] * x_rp[i])))
    end
end

println("\n================================================================================")
println("4. CALCUL DU PROBLÈME WAIT-AND-SEE (WS)")
println("================================================================================")

ws_vals = zeros(Float64, S)
t_ws_start = time()
Threads.@threads for s in 1:S
    r_h_s = reshape(r_high[:, s], M, 1)
    r_l_s = reshape(r_low[:,  s], M, 1)
    V_h_s = reshape(V_high[:, s], M, 1)
    V_l_s = reshape(V_low[:,  s], M, 1)
    
    res_s = solve_extensive_smilp(
        c_buy, I0, L, kappa,
        r_h_s, r_l_s, V_h_s, V_l_s, [1.0];
        lambda = 0.0
    )
    ws_vals[s] = res_s.obj_val
end
WS_val = mean(ws_vals)
t_ws_total = time() - t_ws_start

println(@sprintf("Valeur optimale WS  : %.2f GP (Temps total : %.3f s pour 334 résolutions)", WS_val, t_ws_total))

println("\n================================================================================")
println("5. CALCUL DE VSS, EVPI ET VALIDATION DES ASSERTIONS THÉORIQUES")
println("================================================================================")

VSS  = RP_val - EEV_val
EVPI = WS_val - RP_val

println(@sprintf("EV   : %12.2f GP", EV_val))
println(@sprintf("EEV  : %12.2f GP (%.2f %% de RP)", EEV_val, (EEV_val / RP_val) * 100))
println(@sprintf("RP   : %12.2f GP (100.00 %%)", RP_val))
println(@sprintf("WS   : %12.2f GP (%.2f %% de RP)", WS_val, (WS_val / RP_val) * 100))
println(@sprintf("VSS  : %12.2f GP (+%.2f %% de gain stochastique)", VSS, (VSS / EEV_val) * 100))
println(@sprintf("EVPI : %12.2f GP (+%.2f %% de marge parfaite)", EVPI, (EVPI / RP_val) * 100))

# Assertions strictes du cours avec tolérance relative adaptée aux grandeurs d'optimisation
@assert EEV_val <= RP_val * (1.0 + 1e-5) "Erreur mathématique : EEV ($(EEV_val)) > RP ($(RP_val))"
@assert RP_val  <= WS_val * (1.0 + 1e-5) "Erreur mathématique : RP ($(RP_val)) > WS ($(WS_val))"
@assert VSS     >= -1e-5 * max(1.0, abs(RP_val)) "VSS doit être positif ou nul ($(VSS))"
@assert EVPI    >= -1e-5 * max(1.0, abs(WS_val)) "EVPI doit être positif ou nul ($(EVPI))"

println("\n✓ Toutes les assertions théoriques (EEV <= RP <= WS, VSS >= 0, EVPI >= 0) sont vérifiées !")

println("\n================================================================================")
println("6. GÉNÉRATION DU TABLEAU 2 LATEX (results/tables/tab2_vss_evpi.tex)")
println("================================================================================")

# Portefeuilles sélectionnés (triés par ordre alphabétique des noms d'objets)
ev_sorted_idx = sort([i for i in 1:M if z_ev[i] == 1], by = i -> F2P_ITEMS_100[i].name)
rp_sorted_idx = sort([i for i in 1:M if z_rp[i] == 1], by = i -> F2P_ITEMS_100[i].name)
items_ev_desc = [
    @sprintf("\\emph{%s} (\$%s\$)", F2P_ITEMS_100[i].name, format_gp(x_ev[i]))
    for i in ev_sorted_idx
]
items_rp_desc = [
    @sprintf("\\emph{%s} (\$%s\$)", F2P_ITEMS_100[i].name, format_gp(x_rp[i]))
    for i in rp_sorted_idx
]

eev_pct_str  = replace(@sprintf("%.1f", (EEV_val/RP_val)*100), "." => "{,}")
ws_pct_str   = replace(@sprintf("%.1f", (WS_val/RP_val)*100), "." => "{,}")
vss_pct_str  = replace(@sprintf("%.2f", (VSS/EEV_val)*100), "." => "{,}")
evpi_pct_str = replace(@sprintf("%.1f", (EVPI/RP_val)*100), "." => "{,}")

tab2_content = """
\\begin{table}[htbp]
\\centering
\\small
\\setlength{\\tabcolsep}{3pt}
\\caption{Solutions de référence et valeur de l'aléa (\$\\text{VSS}\$ et \$\\text{EVPI}\$, forme extensive continue au \$2^{\\text{e}}\$~étage)}
\\label{tab:vss_evpi_real}
\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccc@{}}
\\toprule
\\textbf{Configuration / Décision} & \\textbf{Symbole} & \\textbf{Profit moyen} & \\textbf{Écart à RP} & \\textbf{Rapport à RP} \\\\
\\midrule
Scénario moyen déterministe        & \$\\text{EV}\$   & \$$(format_gp(EV_val))\\text{~GP}\$ & --\$^\\dagger\$                    & --\$^\\dagger\$ \\\\
Évaluation de EV sur \$\\mathcal{S}\$ & \$\\text{EEV}\$  & \$$(format_gp(EEV_val))\\text{~GP}\$ & \$$(format_gp(EEV_val - RP_val))\\text{~GP}\$   & \$$(eev_pct_str)\\,\\%\$ \\\\
Solution stochastique (recours)     & \$\\text{RP}\$   & \$$(format_gp(RP_val))\\text{~GP}\$ & Référence (\$0\$)       & \$100{,}0\\,\\%\$ \\\\
Information parfaite (omniscient)   & \$\\text{WS}\$   & \$$(format_gp(WS_val))\\text{~GP}\$ & \$+$(format_gp(WS_val - RP_val))\\text{~GP}\$ & \$$(ws_pct_str)\\,\\%\$ \\\\
\\midrule
\\textbf{Valeur de la solution stochastique} & \$\\mathbf{VSS}\$  & \$\\mathbf{$(format_gp(VSS))\\text{~GP}}\$   & \\multicolumn{2}{c}{\$\\text{RP} - \\text{EEV} \\quad (+$(vss_pct_str)\\,\\%\\text{ face à EEV})\$} \\\\
\\textbf{Valeur de l'information parfaite}   & \$\\mathbf{EVPI}\$ & \$\\mathbf{$(format_gp(EVPI))\\text{~GP}}\$ & \\multicolumn{2}{c}{\$\\text{WS} - \\text{RP} \\quad (+$(evpi_pct_str)\\,\\%\\text{ face à RP})\$} \\\\
\\midrule
\\multicolumn{5}{@{}l}{\\textbf{Portefeuilles d'ouverture sélectionnés (\$K = 3\$ cases, \$B = 10\\text{\\,M~GP}\$, \$\\lambda = 0\$) :}} \\\\
\\multicolumn{2}{@{}l}{\\textit{Solution déterministe (\$\\text{EV}\$) :}} & \\multicolumn{3}{l}{$(join(items_ev_desc, ", "))} \\\\
\\multicolumn{2}{@{}l}{\\textit{Solution stochastique (\$\\text{RP}\$) :}}   & \\multicolumn{3}{l}{$(join(items_rp_desc, ", "))} \\\\
\\bottomrule
\\multicolumn{5}{@{}p{\\textwidth}@{}}{\\footnotesize\$^\\dagger\$ \$\\text{EV}\$ est évaluée sur l'unique scénario moyen anticipé (non comparable directement à \$\\text{RP}\$ sur \$\\mathcal{S}\$).} \\\\
\\end{tabular*}
\\end{table}
"""

open("results/tables/tab2_vss_evpi.tex", "w") do f
    write(f, tab2_content)
end

println("✓ Tableau 2 généré avec succès dans results/tables/tab2_vss_evpi.tex !")
