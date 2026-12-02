# ==============================================================================
# Script 01: Acquisition des Données OSRS Wiki, Nettoyage et Split Train/Test
# Projet IFT 6512 - Programmation stochastique (Automne 2026)
# Étudiant : Gabriel Beaudoin
# ==============================================================================

include("00_config.jl")
using .Config
using HTTP
using JSON3
using DataFrames
using CSV
using Statistics
using Printf
using Dates

# Création des dossiers cibles pour reproductibilité immédiate
mkpath("data")
mkpath("results/tables")
mkpath("results/figures")

function generate_tab1_from_local_csvs()
    df_map = CSV.read("data/mapping_f2p_100.csv", DataFrame)
    df_ts  = CSV.read("data/timeseries_raw_365d.csv", DataFrame)
    df_day335 = filter(r -> r.day_idx == 335, df_ts)
    df_train  = filter(r -> r.day_idx <= 335, df_ts)
    c_buy_335 = Dict(r.item_id => r.low_price for r in eachrow(df_day335))

    short_names = Dict(
        1 => "Runes et munitions",
        2 => "Minerais, lingots et bois",
        3 => "Nourriture, potions et prière",
        4 => "Gemmes, joaillerie et artisanat",
        5 => "Équipements de rune et de boss"
    )

    tab1_rows = String[]
    for g in 1:5
        items_g = filter(x -> x.sector == g, F2P_ITEMS_100)
        ids_g = Set(x.id for x in items_g)
        nb_objets = length(items_g)
        avg_c_buy = mean([c_buy_335[x.id] for x in items_g])

        sub_ts = filter(r -> r.item_id in ids_g, df_train)
        spreads = [(r.high_price - tax_ge(r.high_price) - r.low_price) / max(1, r.low_price) for r in eachrow(sub_ts)]
        vols    = [r.high_vol + r.low_vol for r in eachrow(sub_ts)]
        mean_spread = mean(spreads) * 100.0
        mean_vol    = mean(vols)
        mean_lim    = mean([df_map[df_map.id .== x.id, :buy_limit][1] for x in items_g])

        spread_str = replace(@sprintf("%.2f", mean_spread), "." => "{,}")
        push!(tab1_rows, @sprintf("%s & %d & %s~GP & %s\\,\\%% & %s & %s \\\\",
            short_names[g], nb_objets,
            format_gp(round(Int, avg_c_buy)),
            spread_str,
            format_gp(round(Int, mean_vol)),
            format_gp(round(Int, mean_lim))
        ))
    end

    tab1_content = """
\\begin{table}[htbp]
\\centering
\\footnotesize
\\setlength{\\tabcolsep}{3pt}
\\caption{Caractéristiques des cinq catégories d'objets (entraînement, 335~jours ; marge nette intrajournalière moyenne \$(P_{i,\\tau}^{\\mathrm{high}} - \\text{taxe} - P_{i,\\tau}^{\\mathrm{low}})/P_{i,\\tau}^{\\mathrm{low}}\$)}
\\label{tab:sector_summary_real}
\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccc@{}}
\\toprule
\\textbf{Catégorie} & \\textbf{Obj.} & \\textbf{Cours moy.\\ (jour\\,335)} & \\textbf{Marge (335\\,j)} & \\textbf{Vol.\\ moy.\\ (u./j)} & \\textbf{Quota moy.\\ (\$L_i\$)} \\\\
\\midrule
$(join(tab1_rows, "\n"))
\\bottomrule
\\end{tabular*}
\\end{table}
"""
    open("results/tables/tab1_sector_summary.tex", "w") do f
        write(f, tab1_content)
    end
end

const FORCE_REFRESH = ("--refresh" in ARGS)
if !FORCE_REFRESH &&
   isfile("data/mapping_f2p_100.csv") &&
   isfile("data/timeseries_raw_365d.csv") &&
   isfile("data/scenarios_train_334.csv") &&
   isfile("data/test_30d.csv")
    generate_tab1_from_local_csvs()
    println("✓ Données locales figées détectées dans data/ et Tableau 1 synchronisé (Reproductibilité exacte garantie).")
    println("  (Astuce : utilisez `--refresh` pour forcer un nouveau téléchargement depuis l'API OSRS Wiki).")
    if abspath(PROGRAM_FILE) == @__FILE__
        exit(0)
    else
        return
    end
end

const HEADERS = ["User-Agent" => "IFT6512_Stochastic_Programming_UdeM - GabrielBeaudoin"]
const BASE_URL = "https://prices.runescape.wiki/api/v1/osrs"

println("================================================================================")
println("ÉTAPE 1 : Récupération des métadonnées (/mapping) pour les 100 objets F2P")
println("================================================================================")

mapping_url = "$BASE_URL/mapping"
resp = HTTP.get(mapping_url, HEADERS; retry=true, retries=3, readtimeout=15)
@assert resp.status == 200 "Échec de récupération de /mapping"
mapping_data = JSON3.read(String(resp.body))

# Indexation des métadonnées par item id
wiki_meta = Dict{Int, Any}()
for item in mapping_data
    wiki_meta[item[:id]] = item
end

# Construction du DataFrame des métadonnées F2P
mapping_rows = []
for item in F2P_ITEMS_100
    @assert haskey(wiki_meta, item.id) "Erreur d'intégrité : L'ID $(item.id) ($(item.name)) est introuvable dans le mapping officiel du Wiki OSRS !"
    wm = wiki_meta[item.id]
    lim = get(wm, :limit, item.fallback_limit)
    lim_val = (lim === nothing || lim <= 0) ? item.fallback_limit : Int(lim)
    push!(mapping_rows, (
        id = item.id,
        name = item.name,
        sector = item.sector,
        sector_name = item.sector_name,
        kappa = item.kappa,
        buy_limit = lim_val,
        members = get(wm, :members, false)
    ))
end
df_mapping = DataFrame(mapping_rows)
@assert all(df_mapping.members .== false) "Erreur d'intégrité : des commodités membres (P2P) ont été détectées dans le mapping F2P !"
CSV.write("data/mapping_f2p_100.csv", df_mapping)
println("✓ Métadonnées sauvegardées dans data/mapping_f2p_100.csv ($(nrow(df_mapping)) commodités)")

println("\n================================================================================")
println("ÉTAPE 2 : Récupération des séries temporelles (365 jours x 100 objets)")
println("================================================================================")

item_series = Dict{Int, Vector{NamedTuple{(:timestamp, :avgHighPrice, :avgLowPrice, :highPriceVolume, :lowPriceVolume), Tuple{Int64, Union{Nothing, Int64}, Union{Nothing, Int64}, Int64, Int64}}}}()

for (idx, item) in enumerate(F2P_ITEMS_100)
    ts_url = "$BASE_URL/timeseries?timestep=24h&id=$(item.id)"
    r = HTTP.get(ts_url, HEADERS; retry=true, retries=3, readtimeout=15)
    @assert r.status == 200 "Échec requête timeseries pour ID $(item.id)"
    raw_json = JSON3.read(String(r.body))
    data_pts = raw_json[:data]
    
    pts = []
    for d in data_pts
        t_stamp = Int64(d[:timestamp])
        hp = get(d, :avgHighPrice, nothing)
        lp = get(d, :avgLowPrice, nothing)
        hv = get(d, :highPriceVolume, 0)
        lv = get(d, :lowPriceVolume, 0)
        
        hp_val = (hp === nothing) ? nothing : Int64(hp)
        lp_val = (lp === nothing) ? nothing : Int64(lp)
        hv_val = (hv === nothing) ? 0 : Int64(hv)
        lv_val = (lv === nothing) ? 0 : Int64(lv)
        
        push!(pts, (
            timestamp = t_stamp,
            avgHighPrice = hp_val,
            avgLowPrice = lp_val,
            highPriceVolume = hv_val,
            lowPriceVolume = lv_val
        ))
    end
    item_series[item.id] = pts
    if idx % 20 == 0 || idx == 100
        @printf("  - %3d / 100 commodités téléchargées...\n", idx)
    end
    sleep(0.12)
end

# Identifier les 365 timestamps les plus récents communs
all_timestamps = Set{Int64}()
for item in F2P_ITEMS_100
    for p in item_series[item.id]
        push!(all_timestamps, p.timestamp)
    end
end
sorted_ts = sort(collect(all_timestamps))
@assert length(sorted_ts) >= 365 "Moins de 365 jours disponibles dans l'API ($(length(sorted_ts)))"
common_365 = sorted_ts[end-364:end]

println("\nGrille temporelle commune : $(length(common_365)) jours identifiés.")
println("Du $(unix2datetime(common_365[1])) au $(unix2datetime(common_365[end]))")

# Nettoyage et alignement (Forward-fill, Backward-fill, arbitrage prix)
raw_rows = []
# Stockage pour matrice complète : item_id => vecteur de 365 NamedTuples complets
aligned_data = Dict{Int, Vector{Any}}()

for item in F2P_ITEMS_100
    pts_dict = Dict(p.timestamp => p for p in item_series[item.id])
    series_365 = []
    
    last_hp = 0
    last_lp = 0
    # Premier passage pour backward fill si le début est vide (restreint aux 335 jours d'entraînement)
    first_valid_hp = 0
    first_valid_lp = 0
    for ts in common_365[1:335]
        if haskey(pts_dict, ts)
            p = pts_dict[ts]
            if p.avgHighPrice !== nothing && first_valid_hp == 0
                first_valid_hp = p.avgHighPrice
            end
            if p.avgLowPrice !== nothing && first_valid_lp == 0
                first_valid_lp = p.avgLowPrice
            end
            if first_valid_hp != 0 && first_valid_lp != 0
                break
            end
        end
    end
    if first_valid_hp == 0; first_valid_hp = 1; end
    if first_valid_lp == 0; first_valid_lp = 1; end
    
    last_hp = first_valid_hp
    last_lp = first_valid_lp
    
    for (day_idx, ts) in enumerate(common_365)
        hp = last_hp
        lp = last_lp
        hv = 0
        lv = 0
        if haskey(pts_dict, ts)
            p = pts_dict[ts]
            if p.avgHighPrice !== nothing; hp = p.avgHighPrice; end
            if p.avgLowPrice !== nothing; lp = p.avgLowPrice; end
            hv = p.highPriceVolume
            lv = p.lowPriceVolume
        end
        # Assurer hp >= lp >= 1
        lp = max(1, lp)
        hp = max(lp, hp)
        last_hp = hp
        last_lp = lp
        
        entry = (
            day_idx = day_idx,
            timestamp = ts,
            date = string(Date(unix2datetime(ts))),
            item_id = item.id,
            name = item.name,
            sector = item.sector,
            high_price = hp,
            low_price = lp,
            high_vol = hv,
            low_vol = lv
        )
        push!(series_365, entry)
        push!(raw_rows, entry)
    end
    aligned_data[item.id] = series_365
end

df_raw = DataFrame(raw_rows)
CSV.write("data/timeseries_raw_365d.csv", df_raw)
println("✓ Séries temporelles nettoyées sauvegardées dans data/timeseries_raw_365d.csv ($(nrow(df_raw)) lignes)")

println("\n================================================================================")
println("ÉTAPE 3 : Construction des 334 Scénarios d'Entraînement et du Jeu de Test (30j)")
println("================================================================================")

# Entraînement : T_train = 335 jours (tau de 1 à 335) => 334 transitions tau -> tau+1
# Référence buy_price au matin du jour 335 : c_buy[i] = P_{i, 335}^low
c_buy_ref = Dict(item.id => aligned_data[item.id][335].low_price for item in F2P_ITEMS_100)

scenarios_rows = []
for s in 1:334
    tau = s
    for item in F2P_ITEMS_100
        d_tau     = aligned_data[item.id][tau]
        d_tau_next = aligned_data[item.id][tau + 1]
        
        rho_high = d_tau_next.high_price / d_tau.low_price
        rho_low  = d_tau_next.low_price  / d_tau.low_price
        
        c_buy = c_buy_ref[item.id]
        p_proj_high = max(1, round(Int, c_buy * rho_high))
        p_proj_low  = max(1, round(Int, c_buy * rho_low))
        
        r_high = p_proj_high - tax_ge(p_proj_high)
        r_low  = p_proj_low  - tax_ge(p_proj_low)
        
        v_high = d_tau_next.high_vol
        v_low  = d_tau_next.low_vol
        
        push!(scenarios_rows, (
            scenario_id = s,
            item_id = item.id,
            name = item.name,
            sector = item.sector,
            c_buy = c_buy,
            rho_high = rho_high,
            rho_low = rho_low,
            proj_p_high = p_proj_high,
            proj_p_low = p_proj_low,
            proj_r_high = r_high,
            proj_r_low = r_low,
            proj_v_high = v_high,
            proj_v_low = v_low
        ))
    end
end
df_scenarios = DataFrame(scenarios_rows)
CSV.write("data/scenarios_train_334.csv", df_scenarios)
println("✓ 334 Scénarios d'entraînement sauvegardés dans data/scenarios_train_334.csv ($(nrow(df_scenarios)) lignes)")

# Jeu de test : 30 jours (t = 1..30)
# Matin t : tau = 334 + t => c_buy = P_{i, 334+t}^low
# Soir t  : tau_next = 335 + t => Real high/low prices and volumes
test_rows = []
for t in 1:30
    tau_morning = 334 + t
    tau_evening = 335 + t
    for item in F2P_ITEMS_100
        d_morn = aligned_data[item.id][tau_morning]
        d_even = aligned_data[item.id][tau_evening]
        
        c_buy = d_morn.low_price
        p_real_high = d_even.high_price
        p_real_low  = d_even.low_price
        r_real_high = p_real_high - tax_ge(p_real_high)
        r_real_low  = p_real_low  - tax_ge(p_real_low)
        
        push!(test_rows, (
            test_day = t,
            date = d_even.date,
            item_id = item.id,
            name = item.name,
            sector = item.sector,
            c_buy = c_buy,
            real_p_high = p_real_high,
            real_p_low = p_real_low,
            real_r_high = r_real_high,
            real_r_low = r_real_low,
            real_v_high = d_even.high_vol,
            real_v_low = d_even.low_vol
        ))
    end
end
df_test = DataFrame(test_rows)
CSV.write("data/test_30d.csv", df_test)
println("✓ Jeu de test 30 jours sauvegardé dans data/test_30d.csv ($(nrow(df_test)) lignes)")

println("\n================================================================================")
println("ÉTAPE 4 : Génération du Tableau 1 LaTeX (Synthèse Sectorielle)")
println("================================================================================")

generate_tab1_from_local_csvs()
println("✓ Tableau 1 généré dans results/tables/tab1_sector_summary.tex")
println("\nPipeline d'acquisition et de préparation des données terminé avec succès !")
