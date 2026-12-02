# ==============================================================================
# Script 07: Diagnostics Statistiques, Vérification LP/MIP & Traçabilité Texte
# Projet IFT 6512 - Programmation stochastique (Automne 2026)
# Étudiant : Gabriel Beaudoin
# ==============================================================================
# Ce script léger lit uniquement les données figées dans data/ et vérifie
# l'ensemble des statistiques descriptives, conditionnelles, polyédrales (LP/MIP)
# et SAA rapportées dans le texte de rapport_final.tex.

include("00_config.jl")
include("02_model_smilp.jl")

using .Config
using .ModelSMILP
using JuMP
using CSV
using DataFrames
using Dates
using Statistics
using Printf
using Random

Random.seed!(RANDOM_SEED)

# Fonctions pures Julia pour les p-valeurs unilatérales (Student-t et Normale)
function simpson_integral(f, a::Float64, b::Float64, n::Int = 2000)
    @assert iseven(n) && n >= 2
    b <= a && return 0.0
    h = (b - a) / n
    s = f(a) + f(b)
    for k in 1:(n - 1)
        s += (isodd(k) ? 4.0 : 2.0) * f(a + k * h)
    end
    return s * h / 3.0
end

function student_t_one_sided_p(t_val::Float64, df::Int)
    f(w) = (1.0 - w^2)^(0.5 * df - 1.0)
    denom = simpson_integral(f, 0.0, 1.0, 2000)
    w0 = abs(t_val) / sqrt(df + t_val^2)
    tail = 0.5 * simpson_integral(f, w0, 1.0, 2000) / denom
    return t_val >= 0.0 ? tail : 1.0 - tail
end

function normal_one_sided_p(z_val::Float64)
    az = abs(z_val)
    if az > 8.0
        tail = exp(-0.5 * az^2) / (az * sqrt(2.0 * pi))
    else
        g(u) = exp(-0.5 * u^2)
        tail = 0.5 - simpson_integral(g, 0.0, az, 2000) / sqrt(2.0 * pi)
    end
    return z_val >= 0.0 ? tail : 1.0 - tail
end

function run_diagnostics()
println("================================================================================")
println("1. DIAGNOSTICS DES DONNÉES D'ENTRAÎNEMENT (335 JOURS, 100 OBJETS)")
println("================================================================================")

df_map       = CSV.read("data/mapping_f2p_100.csv", DataFrame)
df_ts        = CSV.read("data/timeseries_raw_365d.csv", DataFrame)
df_scenarios = CSV.read("data/scenarios_train_334.csv", DataFrame)

df_train = filter(r -> r.day_idx <= 335, df_ts)
n_train_obs = nrow(df_train)
n_zero_tot  = count(r -> (r.high_vol + r.low_vol) == 0, eachrow(df_train))
n_zero_any  = count(r -> r.high_vol == 0 || r.low_vol == 0, eachrow(df_train))

medians_train = [median(filter(r -> r.item_id == item.id, df_train).high_vol .+
                        filter(r -> r.item_id == item.id, df_train).low_vol)
                 for item in F2P_ITEMS_100]
min_med_vol, min_med_idx = findmin(medians_train)

println(@sprintf("Observations d'entraînement : %d | Volume total nul : %d | Volume high ou low nul : %d",
    n_train_obs, n_zero_tot, n_zero_any))
println(@sprintf("Volume quotidien médian minimal (335 j) : %.1f (%s)",
    min_med_vol, F2P_ITEMS_100[min_med_idx].name))

# Paramètres vectorisés
M = length(F2P_ITEMS_100)
S = 334
id_to_idx = Dict(item.id => i for (i, item) in enumerate(F2P_ITEMS_100))
c_buy = [df_scenarios[(df_scenarios.scenario_id .== 1) .& (df_scenarios.item_id .== item.id), :c_buy][1] for item in F2P_ITEMS_100]
L     = [df_map[df_map.id .== item.id, :buy_limit][1] for item in F2P_ITEMS_100]
kappa = [item.kappa for item in F2P_ITEMS_100]
I0    = zeros(Int, M)
prob  = fill(1.0 / S, S)

r_high = zeros(Int, M, S)
r_low  = zeros(Int, M, S)
V_high = zeros(Int, M, S)
V_low  = zeros(Int, M, S)
p_high = zeros(Int, M, S)
for row in eachrow(df_scenarios)
    i = id_to_idx[row.item_id]
    s = row.scenario_id
    r_high[i, s] = row.proj_r_high
    r_low[i, s]  = row.proj_r_low
    V_high[i, s] = row.proj_v_high
    V_low[i, s]  = row.proj_v_low
    p_high[i, s] = row.proj_p_high
end
U_high = [floor(Int, kappa[i] * V_high[i, s]) for i in 1:M, s in 1:S]
U_low  = [floor(Int, kappa[i] * V_low[i, s])  for i in 1:M, s in 1:S]

# Statistiques ciblées sur objets clés (Section 2, 3.1, 4, 6)
idx_death = id_to_idx[560]
idx_air   = id_to_idx[556]
idx_yew   = id_to_idx[1515]
idx_neck  = id_to_idx[1654]
idx_club  = id_to_idx[20756]

println("\n--- Statistiques ciblées d'objets ---")
println(@sprintf("Death rune  : c_buy = %d GP | L = %d | Engagement max = %s GP",
    c_buy[idx_death], L[idx_death], format_gp(c_buy[idx_death] * L[idx_death])))
println(@sprintf("Air rune    : c_buy = %d GP | Vol moy (high+low, 335j) = %.0f | r_high moy = %.2f GP | Marge = %.2f %%",
    c_buy[idx_air],
    mean(filter(r -> r.item_id == 556, df_train).high_vol .+ filter(r -> r.item_id == 556, df_train).low_vol),
    mean(r_high[idx_air, :]),
    (mean(r_high[idx_air, :]) / c_buy[idx_air] - 1.0) * 100.0))

df_yew = filter(r -> r.item_id == 1515, df_train)
yew_spread_gp = mean(df_yew.high_price .- tax_ge.(df_yew.high_price) .- df_yew.low_price)
yew_spread_pct = mean((df_yew.high_price .- tax_ge.(df_yew.high_price) .- df_yew.low_price) ./ df_yew.low_price) * 100.0
println(@sprintf("Yew logs    : low moy = %.1f GP | high moy = %.1f GP | spread net moy = %+.2f GP (%.2f %%) | Jour 335 c_buy = %d GP | p_high moy = %.2f GP | r_high moy = %.2f GP (%.2f GP)",
    mean(df_yew.low_price), mean(df_yew.high_price), yew_spread_gp, yew_spread_pct,
    c_buy[idx_yew], mean(p_high[idx_yew, :]), mean(r_high[idx_yew, :]), mean(r_high[idx_yew, :]) - c_buy[idx_yew]))

println(@sprintf("Gold neckl. : c_buy = %d GP | Vol moy (335j) = %.0f | U_high moy = %.1f | U_high < 18000 : %.1f %% | Marge = %.2f %%",
    c_buy[idx_neck],
    mean(filter(r -> r.item_id == 1654, df_train).high_vol .+ filter(r -> r.item_id == 1654, df_train).low_vol),
    mean(U_high[idx_neck, :]),
    count(<(18000), U_high[idx_neck, :]) / S * 100.0,
    (mean(r_high[idx_neck, :]) / c_buy[idx_neck] - 1.0) * 100.0))

println(@sprintf("Hill g. club: c_buy = %d GP | V_high moy = %.1f | U_high moy = %.2f | max(U_high) = %d | <=8 : %.1f %% | <8 : %.1f %% | <6 : %.1f %% | Marge = %.1f GP",
    c_buy[idx_club], mean(V_high[idx_club, :]), mean(U_high[idx_club, :]), maximum(U_high[idx_club, :]),
    count(<=(8), U_high[idx_club, :]) / S * 100.0,
    count(<(8), U_high[idx_club, :]) / S * 100.0,
    count(<(6), U_high[idx_club, :]) / S * 100.0,
    mean(r_high[idx_club, :]) - c_buy[idx_club]))

# Vérifier aussi les 8 équipements rares de C5
c5_items = filter(x -> x.sector == 5, F2P_ITEMS_100)
c5_vols = [(x.name, mean(filter(r -> r.item_id == x.id, df_train).high_vol .+ filter(r -> r.item_id == x.id, df_train).low_vol)) for x in c5_items]
sort!(c5_vols, by = x -> x[2])
println("8 objets les moins liquides de C5 (vol moy 335j) : ", join([@sprintf("%s (%.0f)", n, v) for (n, v) in c5_vols[1:8]], ", "))

println("\n================================================================================")
println("2. DIAGNOSTICS INTRA-ÉCHANTILLON RP vs EEV & FRACTIONNEMENT LP/MIP")
println("================================================================================")

mean_r_high = reshape([mean(r_high[i, :]) for i in 1:M], M, 1)
mean_r_low  = reshape([mean(r_low[i, :])  for i in 1:M], M, 1)
mean_V_high = reshape([mean(V_high[i, :]) for i in 1:M], M, 1)
mean_V_low  = reshape([mean(V_low[i, :])  for i in 1:M], M, 1)

res_ev  = solve_extensive_smilp(c_buy, I0, L, kappa, mean_r_high, mean_r_low, mean_V_high, mean_V_low, [1.0]; lambda=0.0)
res_eev = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; fixed_first_stage=(res_ev.z, res_ev.x), lambda=0.0)
res_rp  = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; lambda=0.0)

# Nombre de scénarios fractionnaires au 2e étage de res_rp
y_h_vals = value.(res_rp.model[:y_high])
y_l_vals = value.(res_rp.model[:y_low])
w_vals   = value.(res_rp.model[:w])
v_rp     = value.(res_rp.model[:v])
v_eev    = value.(res_eev.model[:v])

frac_scenarios = 0
for s in 1:S
    is_frac = any(i -> abs(y_h_vals[i, s] - round(y_h_vals[i, s])) > 1e-6 ||
                       abs(y_l_vals[i, s] - round(y_l_vals[i, s])) > 1e-6 ||
                       abs(w_vals[i, s]   - round(w_vals[i, s]))   > 1e-6, 1:M)
    if is_frac
        frac_scenarios += 1
    end
end
println(@sprintf("Scénarios avec variables (y,w) fractionnaires (B=10M, λ=0) : %d / %d", frac_scenarios, S))
println(@sprintf("Satisfaction cible gamma=0.70 (v_s <= 1e-4) : RP = %d/%d (%.1f %%) | EEV = %d/%d (%.1f %%)",
    count(<=(1e-4), v_rp), S, count(<=(1e-4), v_rp)/S*100.0,
    count(<=(1e-4), v_eev), S, count(<=(1e-4), v_eev)/S*100.0))

delta_in = res_rp.psi_vals .- res_eev.psi_vals
sigma_delta = std(delta_in)
se_delta    = sigma_delta / sqrt(S)
t_in        = mean(delta_in) / se_delta
p_in_two    = 2.0 * student_t_one_sided_p(abs(t_in), S - 1)
# Quantile bilatéral t_{333, 0.975}
t_crit_333 = 1.967114
ci_low  = mean(delta_in) - t_crit_333 * se_delta
ci_high = mean(delta_in) + t_crit_333 * se_delta
pct_dom = count(>(0.0), delta_in) / S * 100.0
r1_in   = cor(delta_in[1:end-1], delta_in[2:end])
se_ar1  = se_delta * sqrt((1.0 + r1_in) / (1.0 - r1_in))
t_ar1   = mean(delta_in) / se_ar1

println(@sprintf("Écart intra-échantillon RP - EEV : moy = %.1f | std = %.0f | ET = %.0f | t = %.2f | p_bilat = %.3f | IC95 = [%.0f, %.0f] | RP>EEV = %.1f %%",
    mean(delta_in), sigma_delta, se_delta, t_in, p_in_two, ci_low, ci_high, pct_dom))
println(@sprintf("Autocorrélation AR(1) r1 = %.3f | ET_AR1 = %.0f | t_AR1 = %.2f", r1_in, se_ar1, t_ar1))

u_club = U_high[idx_club, :]
for (lbl, mask) in [("U_club < 8", u_club .< 8), ("U_club < 6", u_club .< 6), ("U_club >= 8", u_club .>= 8)]
    println(@sprintf("  Conditionnel %-11s (%3d/%d = %4.1f %%) : RP = %+9.0f | EEV = %+9.0f",
        lbl, count(mask), S, count(mask)/S*100.0, mean(res_rp.psi_vals[mask]), mean(res_eev.psi_vals[mask])))
end

println("\n--- Vérification étendue LP vs MIP (2e étage) ---")
for (B_test, lam_test, gm_test) in [
    (10_000_000, 0.0, 0.70), (10_000_000, 0.05, 0.70), (10_000_000, 0.25, 0.70),
    (10_000_000, 0.30, 0.70), (10_000_000, 0.50, 0.70), (25_000_000, 0.0, 0.70),
    (10_000_000, 0.0, 0.0)
]
    r_lp  = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; B=B_test, lambda=lam_test, gamma=gm_test, integer_second_stage=false)
    r_mip = solve_extensive_smilp(c_buy, I0, L, kappa, r_high, r_low, V_high, V_low, prob; B=B_test, lambda=lam_test, gamma=gm_test, integer_second_stage=true)
    gap_abs = r_lp.obj_val - r_mip.obj_val
    gap_rel = gap_abs / abs(r_mip.obj_val) * 100.0
    println(@sprintf("  B=%4.1fM, λ=%.2f, γ=%.2f | LP = %10.2f | MIP = %10.2f | Écart = %.2f GP (%.4f %%) | z==: %s, x==: %s",
        B_test / 1e6, lam_test, gm_test, r_lp.obj_val, r_mip.obj_val, gap_abs, gap_rel, string(r_lp.z == r_mip.z), string(r_lp.x == r_mip.x)))
end

# Vérification de l'impact des exemptions fiscales spécifiques (> 50 GP : Energy potion(4) et Lobster)
for (ex_id, ex_name) in [(3008, "Energy potion(4)"), (379, "Lobster")]
    idx_ex = id_to_idx[ex_id]
    ex_max_notax = (mean(p_high[idx_ex, :]) - c_buy[idx_ex]) * L[idx_ex]
    println(@sprintf("  Vérification exemption fiscale %-17s : c_buy = %d GP, L = %d, profit max/case sans taxe = %.0f GP (non compétitif)",
        ex_name, c_buy[idx_ex], L[idx_ex], ex_max_notax))
end

# Comparaison marges projetées (334 scé.) vs réalisées (29 j complets de test), volume Gold necklace, plafond achat massue et Old School Bond
println("\n--- Diagnostics hors-échantillon (29 j complets), plafond achat & Bond 13190 ---")
let df_test = CSV.read("data/test_30d.csv", DataFrame)
    for (iid, nm) in [(554, "Fire rune"), (556, "Air rune"), (555, "Water rune"),
                      (1654, "Gold necklace"), (20756, "Hill giant club")]
        i = id_to_idx[iid]
        m_proj = mean((r_high[i, :] .- c_buy[i]) ./ c_buy[i]) * 100.0
        dt = df_test[(df_test.item_id .== iid) .& (df_test.test_day .<= 29), :]
        m_test = mean((dt.real_r_high .- dt.c_buy) ./ dt.c_buy) * 100.0
        println(@sprintf("  Marge %-16s : projetée = %6.2f %% | réalisée (29 j) = %6.2f %%", nm, m_proj, m_test))
    end
    df_neck_tr = filter(r -> r.item_id == 1654, df_train)
    df_neck_te = df_test[(df_test.item_id .== 1654) .& (df_test.test_day .<= 29), :]
    vh_tr, vh_te = mean(df_neck_tr.high_vol), mean(df_neck_te.real_v_high)
    vt_tr, vt_te = mean(df_neck_tr.high_vol .+ df_neck_tr.low_vol), mean(df_neck_te.real_v_high .+ df_neck_te.real_v_low)
    println(@sprintf("  Gold necklace (335 j train vs 29 j test) : V_high = %.0f vs %.0f (%+.1f %%) | V_tot = %.0f vs %.0f (%+.1f %%)",
        vh_te, vh_tr, 100.0 * (vh_te / vh_tr - 1.0), vt_te, vt_tr, 100.0 * (vt_te / vt_tr - 1.0)))
end
let u_low_club = U_low[idx_club, :]
    println(@sprintf("  Hill giant club (plafond achat U_low) : V_low moy = %.1f (méd = %.1f) | U_low < 6 : %.1f %% | U_low < 8 : %.1f %%",
        mean(V_low[idx_club, :]), median(V_low[idx_club, :]),
        count(<(6), u_low_club) / S * 100.0, count(<(8), u_low_club) / S * 100.0))
end
if isfile("data/bond_13190.csv")
    dfb = dropmissing(CSV.read("data/bond_13190.csv", DataFrame), :low)
    dfb_win = filter(r -> Date(2025, 10, 15) <= r.date <= Date(2026, 10, 14), dfb)
    println(@sprintf("  Old School Bond (ID 13190, %s -> %s, %d j) : min = %.2f M | moy = %.2f M | max = %.2f M | au 14/10/2026 = %.2f M",
        first(dfb_win.date), last(dfb_win.date), nrow(dfb_win),
        minimum(dfb_win.low) / 1e6, mean(dfb_win.low) / 1e6, maximum(dfb_win.low) / 1e6, last(dfb_win.low) / 1e6))
end

println("\n================================================================================")
println("3. RÉPARTITION EXACTE DES RÉPLICATIONS SAA (AIR vs FIRE RUNE, N = 100 & 200)")
println("================================================================================")

idx_fire = id_to_idx[554]
for N in [100, 200]
    cnt_exact = 0
    cnt_club_air = 0
    cnt_club_fire = 0
    cnt_club_either = 0
    cnt_club_air_neck = 0
    cnt_club_air_fire = 0
    for m in 1:20
        rng_m = Xoshiro(RANDOM_SEED + 1000 * m)
        idx_s = rand(rng_m, 1:S, N)
        res_N = solve_extensive_smilp(c_buy, I0, L, kappa, r_high[:, idx_s], r_low[:, idx_s], V_high[:, idx_s], V_low[:, idx_s], fill(1.0/N, N); lambda=0.0)
        zN = res_N.z
        cnt_exact         += (zN == res_rp.z) ? 1 : 0
        cnt_club_air      += (zN[idx_club] == 1 && zN[idx_air] == 1) ? 1 : 0
        cnt_club_fire     += (zN[idx_club] == 1 && zN[idx_fire] == 1) ? 1 : 0
        cnt_club_either   += (zN[idx_club] == 1 && (zN[idx_air] == 1 || zN[idx_fire] == 1)) ? 1 : 0
        cnt_club_air_neck += (zN[idx_club] == 1 && zN[idx_air] == 1 && zN[idx_neck] == 1) ? 1 : 0
        cnt_club_air_fire += (zN[idx_club] == 1 && zN[idx_air] == 1 && zN[idx_fire] == 1) ? 1 : 0
    end
    println(@sprintf("  N=%3d : exact z*=%2d/20 | club+Air=%2d/20 | club+Fire=%2d/20 | club+(Air|Fire)=%2d/20 | club+Air+Neck=%2d/20 | club+Air+Fire=%2d/20",
        N, cnt_exact, cnt_club_air, cnt_club_fire, cnt_club_either, cnt_club_air_neck, cnt_club_air_fire))
end

println("\n================================================================================")
println("4. VALIDATION DES FONCTIONS P-VALEURS (TESTÉE SUR T_29 ET N(0,1))")
println("================================================================================")
println(@sprintf("Check t_29 : p(t=1.93) = %.5f | p(t=2.04523) = %.6f (attendu 0.025000)",
    student_t_one_sided_p(1.93, 29), student_t_one_sided_p(2.04523, 29)))
println(@sprintf("Check N(0,1): p(z=2.170) = %.5f | p(z=1.95996) = %.6f (attendu 0.025000)",
    normal_one_sided_p(2.170), normal_one_sided_p(1.95996)))

println("\n✓ Diagnostics terminés avec succès !")
end

run_diagnostics()
