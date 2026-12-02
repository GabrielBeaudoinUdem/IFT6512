# ==============================================================================
# Script 08: Extraction ponctuelle du cours de l'Old School Bond (ID 13190)
# Projet IFT 6512 - Programmation stochastique (Automne 2026)
# Étudiant : Gabriel Beaudoin
# ==============================================================================
# Fige la série journalière dans data/bond_13190.csv afin d'assurer la
# reproductibilité hors-ligne de la comparaison de rentabilité de l'abonnement
# (Section 7.2 du rapport final). Par défaut, réutilise le fichier figé s'il
# existe déjà ; passer `--refresh` pour réinterroger l'API OSRS Wiki.

using HTTP, JSON3, CSV, DataFrames, Dates, Statistics, Printf

const BOND_CSV = "data/bond_13190.csv"
const HEADERS  = ["User-Agent" => "IFT6512_Stochastic_Programming_UdeM - GabrielBeaudoin"]

if isfile(BOND_CSV) && !("--refresh" in ARGS)
    df = CSV.read(BOND_CSV, DataFrame)
    println("✓ Chargement du fichier figé $BOND_CSV ($(nrow(df)) jours : $(first(df.date)) -> $(last(df.date)))")
else
    r = HTTP.get("https://prices.runescape.wiki/api/v1/osrs/timeseries?timestep=24h&id=13190", HEADERS; retry=true)
    @assert r.status == 200 "Erreur HTTP $(r.status) lors de l'extraction de l'Old School Bond"
    pts = JSON3.read(String(r.body))[:data]
    df = DataFrame(
        date = [Date(unix2datetime(Int64(p[:timestamp]))) for p in pts],
        low  = [get(p, :avgLowPrice, nothing) === nothing ? missing : Int64(p[:avgLowPrice]) for p in pts],
        high = [get(p, :avgHighPrice, nothing) === nothing ? missing : Int64(p[:avgHighPrice]) for p in pts]
    )
    CSV.write(BOND_CSV, df)
    println("✓ $BOND_CSV sauvegardé ($(nrow(df)) jours : $(first(df.date)) -> $(last(df.date)))")
end

dfb = dropmissing(df, :low)
dfb_win = filter(r -> Date(2025, 10, 15) <= r.date <= Date(2026, 10, 14), dfb)
println(@sprintf("  Fenêtre chevauchant l'étude (%s -> %s, %d j) : min = %.2f M | moy = %.2f M | max = %.2f M | au 14/10/2026 = %.2f M",
    first(dfb_win.date), last(dfb_win.date), nrow(dfb_win),
    minimum(dfb_win.low) / 1e6, mean(dfb_win.low) / 1e6, maximum(dfb_win.low) / 1e6, last(dfb_win.low) / 1e6))
