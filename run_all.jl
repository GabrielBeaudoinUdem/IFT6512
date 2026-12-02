# ==============================================================================
# Script Maître: Exécution Complète du Pipeline IFT 6512 (Scripts 01 à 07)
# Projet IFT 6512 - Programmation stochastique (Automne 2026)
# Étudiant : Gabriel Beaudoin
# ==============================================================================

using Printf
using Dates

# Détection automatique du profil matériel (poste multi-cœurs >= 4 threads et >= 16 Go RAM)
const IS_MULTICORE_HOST = (Sys.CPU_THREADS >= 4) && (Sys.total_memory() >= 16 * 1024^3)
const FORCE_BASE_MODE   = ("--base" in ARGS)
const USE_FAST_MODE     = !FORCE_BASE_MODE && (IS_MULTICORE_HOST || ("--fast" in ARGS))
const REFRESH_DATA    = ("--refresh" in ARGS)

ram_gb = round(Sys.total_memory() / 1024^3, digits=1)

println("================================================================================")
println("LANCEMENT DU PIPELINE COMPLET : IFT 6512 - PROGRAMMATION STOCHASTIQUE (OSRS GE)")
println("Date d'exécution : $(now())")
println("Environnement    : Julia $VERSION | Arch:$(Sys.ARCH) | CPU: $(Sys.CPU_THREADS) cœurs | RAM: $(ram_gb) Go")
if USE_FAST_MODE
    println("Mode d'exécution : ACCÉLÉRÉ AUTO (Multi-threading --threads=auto activé)")
else
    println("Mode d'exécution : STANDARD SÉQUENTIEL (Compatibilité universelle 1-thread)")
end
println("================================================================================")

scripts = [
    ("src/01_fetch_data.jl",              "01. Extraction API, Nettoyage & Scénarios"),
    ("src/03_metrics_vss_evpi.jl",         "03. Solutions de Référence (EV, EEV, RP, WS, VSS, EVPI)"),
    ("src/04_convergence_saa_benders.jl", "04. Décomposition L-Shaped & Convergence SAA"),
    ("src/05_cvar_frontier.jl",           "05. Frontière Efficiente CVaR & Secteurs"),
    ("src/06_rolling_backtest.jl",        "06. Backtest Glissant 29 Jours & 4 Sensibilités"),
    ("src/07_diagnostics.jl",             "07. Diagnostics Statistiques, LP/MIP & Traçabilité")
]

overall_start = time()

for (idx, (script, label)) in enumerate(scripts)
    println("--------------------------------------------------------------------------------")
    println(@sprintf(">>> [ÉTAPE %d/%d] : %s", idx, length(scripts), label))
    println(@sprintf("    Fichier : %s", script))
    println("--------------------------------------------------------------------------------")
    flush(stdout)
    
    script_args = (idx == 1 && REFRESH_DATA) ? ["--refresh"] : String[]
    
    t0 = time()
    if USE_FAST_MODE
        try
            run(`julia --project=. --threads=auto -O3 $script $script_args`)
        catch err
            @warn "Repli automatique sur le mode séquentiel standard pour $script suite à : $err"
            run(`julia --project=. $script $script_args`)
        end
    else
        run(`julia --project=. $script $script_args`)
    end
    dt = time() - t0
    total_elapsed = time() - overall_start
    
    println(@sprintf(">>> [SUCCÈS] %s terminé en %.2f s (Temps total écoulé : %.1f min).\n",
        label, dt, total_elapsed / 60))
    flush(stdout)
end

total_time = time() - overall_start
println("================================================================================")
println(@sprintf("PIPELINE TERMINÉ AVEC SUCCÈS EN %.2f SECONDES (%.2f MINUTES) !", total_time, total_time / 60))
println("Figures sauvegardées dans : results/figures/")
println("Tableaux sauvegardés dans : results/tables/")
println("================================================================================")
