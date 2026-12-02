module Config

export RANDOM_SEED, BUDGET_INIT, K_SLOTS_DEFAULT, M_CYCLES_DEFAULT,
       GAMMA_CASH, Q_SHORT, BETA_CVAR, DELTA_HOLD_RATE,
       ItemMeta, F2P_ITEMS_100, SECTOR_NAMES, tax_ge, holding_penalty,
       format_gp, format_signed_gp

const RANDOM_SEED      = 6512
const BUDGET_INIT      = 10_000_000   # B = 10M GP par défaut
const K_SLOTS_DEFAULT  = 3            # K = 3 slots F2P
const M_CYCLES_DEFAULT = 1            # m_cycles = 1 fenêtre de 4h par défaut
const GAMMA_CASH       = 0.70         # 70% des nouveaux achats reconstitués en cash
const Q_SHORT          = 0.05         # Pénalité de déficit de liquidité (5% par GP manquant)
const BETA_CVAR        = 0.95         # Niveau de confiance CVaR_0.95
const DELTA_HOLD_RATE  = 0.03         # Décote d'immobilisation de slot (3%)

struct ItemMeta
    id::Int
    name::String
    sector::Int
    sector_name::String
    kappa::Float64
    fallback_limit::Int # Utilisé uniquement si l'API /mapping omet temporairement limit
end

const SECTOR_NAMES = Dict(
    1 => "S1: Runes & Munitions",
    2 => "S2: Minerais, Lingots & Bois",
    3 => "S3: Nourriture, Potions & Prière",
    4 => "S4: Gemmes, Joaillerie & Artisanat",
    5 => "S5: Équipements Rune & Boss F2P"
)

# Taxe officielle du Grand Exchange : 2% arrondi à l'entier inférieur, plafonné à 5M GP (Mise à jour Jagex 2025)
@inline function tax_ge(price::Real)::Int
    p = round(Int, price)
    return min(5_000_000, fld(p, 50)) # fld(p, 50) == floor(Int, 0.02 * p) (exonéré si p < 50 GP)
end

# Décote d'immobilisation d'un invendu en banque : delta_i = max(1, round(0.03 * c_buy))
@inline function holding_penalty(c_buy::Real; delta_rate::Float64 = DELTA_HOLD_RATE)::Int
    return max(1, round(Int, delta_rate * c_buy))
end

# Formatage des montants GP pour tableaux LaTeX (ex: 10\,000\,000)
function format_gp(val::Real)
    ival = round(Int, val)
    s = string(abs(ival))
    parts = []
    while length(s) > 3
        pushfirst!(parts, s[end-2:end])
        s = s[1:end-3]
    end
    pushfirst!(parts, s)
    res = join(parts, "\\,")
    return ival < 0 ? "-" * res : res
end

function format_signed_gp(val::Real)
    ival = round(Int, val)
    return (ival >= 0 ? "+" : "") * format_gp(ival)
end

const F2P_ITEMS_100 = [
    # Secteur 1 : Runes, Flèches & Munitions F2P (kappa = 0.02)
    ItemMeta(561, "Nature rune", 1, SECTOR_NAMES[1], 0.02, 18000),
    ItemMeta(560, "Death rune", 1, SECTOR_NAMES[1], 0.02, 25000),
    ItemMeta(563, "Law rune", 1, SECTOR_NAMES[1], 0.02, 18000),
    ItemMeta(564, "Cosmic rune", 1, SECTOR_NAMES[1], 0.02, 18000),
    ItemMeta(562, "Chaos rune", 1, SECTOR_NAMES[1], 0.02, 18000),
    ItemMeta(554, "Fire rune", 1, SECTOR_NAMES[1], 0.02, 50000),
    ItemMeta(555, "Water rune", 1, SECTOR_NAMES[1], 0.02, 50000),
    ItemMeta(556, "Air rune", 1, SECTOR_NAMES[1], 0.02, 50000),
    ItemMeta(557, "Earth rune", 1, SECTOR_NAMES[1], 0.02, 50000),
    ItemMeta(558, "Mind rune", 1, SECTOR_NAMES[1], 0.02, 18000),
    ItemMeta(559, "Body rune", 1, SECTOR_NAMES[1], 0.02, 18000),
    ItemMeta(849, "Willow shortbow", 1, SECTOR_NAMES[1], 0.02, 18000),
    ItemMeta(890, "Adamant arrow", 1, SECTOR_NAMES[1], 0.02, 11000),
    ItemMeta(888, "Mithril arrow", 1, SECTOR_NAMES[1], 0.02, 7000),
    ItemMeta(886, "Steel arrow", 1, SECTOR_NAMES[1], 0.02, 7000),
    ItemMeta(884, "Iron arrow", 1, SECTOR_NAMES[1], 0.02, 7000),
    ItemMeta(882, "Bronze arrow", 1, SECTOR_NAMES[1], 0.02, 7000),
    ItemMeta(314, "Feather", 1, SECTOR_NAMES[1], 0.02, 30000),
    ItemMeta(841, "Shortbow", 1, SECTOR_NAMES[1], 0.02, 18000),
    ItemMeta(843, "Oak shortbow", 1, SECTOR_NAMES[1], 0.02, 18000),

    # Secteur 2 : Minerais, Lingots, Bois & Ressources d'Extraction F2P (kappa = 0.02)
    ItemMeta(451,  "Runite ore", 2, SECTOR_NAMES[2], 0.02, 4500),
    ItemMeta(2363, "Runite bar", 2, SECTOR_NAMES[2], 0.02, 10000),
    ItemMeta(449,  "Adamantite ore", 2, SECTOR_NAMES[2], 0.02, 4500),
    ItemMeta(2361, "Adamantite bar", 2, SECTOR_NAMES[2], 0.02, 10000),
    ItemMeta(447,  "Mithril ore", 2, SECTOR_NAMES[2], 0.02, 13000),
    ItemMeta(2359, "Mithril bar", 2, SECTOR_NAMES[2], 0.02, 10000),
    ItemMeta(453,  "Coal", 2, SECTOR_NAMES[2], 0.02, 13000),
    ItemMeta(444,  "Gold ore", 2, SECTOR_NAMES[2], 0.02, 30000),
    ItemMeta(2357, "Gold bar", 2, SECTOR_NAMES[2], 0.02, 10000),
    ItemMeta(440,  "Iron ore", 2, SECTOR_NAMES[2], 0.02, 13000),
    ItemMeta(2353, "Steel bar", 2, SECTOR_NAMES[2], 0.02, 10000),
    ItemMeta(442,  "Silver ore", 2, SECTOR_NAMES[2], 0.02, 13000),
    ItemMeta(2355, "Silver bar", 2, SECTOR_NAMES[2], 0.02, 10000),
    ItemMeta(2349, "Bronze bar", 2, SECTOR_NAMES[2], 0.02, 10000),
    ItemMeta(438,  "Tin ore", 2, SECTOR_NAMES[2], 0.02, 13000),
    ItemMeta(436,  "Copper ore", 2, SECTOR_NAMES[2], 0.02, 13000),
    ItemMeta(434,  "Clay", 2, SECTOR_NAMES[2], 0.02, 13000),
    ItemMeta(1761, "Soft clay", 2, SECTOR_NAMES[2], 0.02, 13000),
    ItemMeta(1515, "Yew logs", 2, SECTOR_NAMES[2], 0.02, 12000),
    ItemMeta(1517, "Maple logs", 2, SECTOR_NAMES[2], 0.02, 15000),

    # Secteur 3 : Nourriture de Combat, Poissons, Potions & Prière F2P (kappa = 0.05)
    ItemMeta(371,  "Raw swordfish", 3, SECTOR_NAMES[3], 0.05, 15000),
    ItemMeta(373,  "Swordfish", 3, SECTOR_NAMES[3], 0.05, 6000),
    ItemMeta(377,  "Raw lobster", 3, SECTOR_NAMES[3], 0.05, 15000),
    ItemMeta(379,  "Lobster", 3, SECTOR_NAMES[3], 0.05, 6000),
    ItemMeta(359,  "Raw tuna", 3, SECTOR_NAMES[3], 0.05, 15000),
    ItemMeta(361,  "Tuna", 3, SECTOR_NAMES[3], 0.05, 6000),
    ItemMeta(331,  "Raw salmon", 3, SECTOR_NAMES[3], 0.05, 15000),
    ItemMeta(329,  "Salmon", 3, SECTOR_NAMES[3], 0.05, 6000),
    ItemMeta(335,  "Raw trout", 3, SECTOR_NAMES[3], 0.05, 15000),
    ItemMeta(333,  "Trout", 3, SECTOR_NAMES[3], 0.05, 6000),
    ItemMeta(2297, "Anchovy pizza", 3, SECTOR_NAMES[3], 0.05, 10000),
    ItemMeta(2289, "Plain pizza", 3, SECTOR_NAMES[3], 0.05, 10000),
    ItemMeta(321,  "Raw anchovies", 3, SECTOR_NAMES[3], 0.05, 13000),
    ItemMeta(532,  "Big bones", 3, SECTOR_NAMES[3], 0.05, 3000),
    ItemMeta(526,  "Bones", 3, SECTOR_NAMES[3], 0.05, 3000),
    ItemMeta(245,  "Wine of zamorak", 3, SECTOR_NAMES[3], 0.05, 11000),
    ItemMeta(225,  "Limpwurt root", 3, SECTOR_NAMES[3], 0.05, 13000),
    ItemMeta(113,  "Strength potion(4)", 3, SECTOR_NAMES[3], 0.05, 2000),
    ItemMeta(115,  "Strength potion(3)", 3, SECTOR_NAMES[3], 0.05, 2000),
    ItemMeta(3008, "Energy potion(4)", 3, SECTOR_NAMES[3], 0.05, 2000),

    # Secteur 4 : Gemmes, Joaillerie, Peaux & Artisanat F2P (kappa = 0.05)
    ItemMeta(1617, "Uncut diamond", 4, SECTOR_NAMES[4], 0.05, 10000),
    ItemMeta(1601, "Diamond", 4, SECTOR_NAMES[4], 0.05, 11000),
    ItemMeta(1619, "Uncut ruby", 4, SECTOR_NAMES[4], 0.05, 10000),
    ItemMeta(1603, "Ruby", 4, SECTOR_NAMES[4], 0.05, 13000),
    ItemMeta(1621, "Uncut emerald", 4, SECTOR_NAMES[4], 0.05, 10000),
    ItemMeta(1605, "Emerald", 4, SECTOR_NAMES[4], 0.05, 13000),
    ItemMeta(1623, "Uncut sapphire", 4, SECTOR_NAMES[4], 0.05, 10000),
    ItemMeta(1607, "Sapphire", 4, SECTOR_NAMES[4], 0.05, 13000),
    ItemMeta(1681, "Diamond amulet (u)", 4, SECTOR_NAMES[4], 0.05, 10000),
    ItemMeta(1679, "Ruby amulet (u)", 4, SECTOR_NAMES[4], 0.05, 10000),
    ItemMeta(1673, "Gold amulet (u)", 4, SECTOR_NAMES[4], 0.05, 18000),
    ItemMeta(1654, "Gold necklace", 4, SECTOR_NAMES[4], 0.05, 18000),
    ItemMeta(1635, "Gold ring", 4, SECTOR_NAMES[4], 0.05, 18000),
    ItemMeta(1739, "Cowhide", 4, SECTOR_NAMES[4], 0.05, 13000),
    ItemMeta(1741, "Leather", 4, SECTOR_NAMES[4], 0.05, 13000),
    ItemMeta(1743, "Hard leather", 4, SECTOR_NAMES[4], 0.05, 13000),
    ItemMeta(1135, "Green d'hide body", 4, SECTOR_NAMES[4], 0.05, 125),
    ItemMeta(1099, "Green d'hide chaps", 4, SECTOR_NAMES[4], 0.05, 125),
    ItemMeta(1065, "Green d'hide vambraces", 4, SECTOR_NAMES[4], 0.05, 125),
    ItemMeta(1539, "Steel nails", 4, SECTOR_NAMES[4], 0.05, 13000),

    # Secteur 5 : Armures Rune, Équipements Trimmed/God & Butins de Boss F2P (kappa = 0.08)
    ItemMeta(1127,  "Rune platebody", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1079,  "Rune platelegs", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1093,  "Rune plateskirt", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1163,  "Rune full helm", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1201,  "Rune kiteshield", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1319,  "Rune 2h sword", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1333,  "Rune scimitar", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1373,  "Rune battleaxe", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1303,  "Rune longsword", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1289,  "Rune sword", 5, SECTOR_NAMES[5], 0.08, 70),
    ItemMeta(1275,  "Rune pickaxe", 5, SECTOR_NAMES[5], 0.08, 40),
    ItemMeta(1359,  "Rune axe", 5, SECTOR_NAMES[5], 0.08, 40),
    ItemMeta(2615,  "Rune platebody (g)", 5, SECTOR_NAMES[5], 0.08, 8),
    ItemMeta(2617,  "Rune platelegs (g)", 5, SECTOR_NAMES[5], 0.08, 8),
    ItemMeta(2619,  "Rune full helm (g)", 5, SECTOR_NAMES[5], 0.08, 8),
    ItemMeta(2621,  "Rune kiteshield (g)", 5, SECTOR_NAMES[5], 0.08, 8),
    ItemMeta(2653,  "Zamorak platebody", 5, SECTOR_NAMES[5], 0.08, 8),
    ItemMeta(2661,  "Saradomin platebody", 5, SECTOR_NAMES[5], 0.08, 8),
    ItemMeta(2669,  "Guthix platebody", 5, SECTOR_NAMES[5], 0.08, 8),
    ItemMeta(20756, "Hill giant club", 5, SECTOR_NAMES[5], 0.08, 125)
]

@assert length(F2P_ITEMS_100) == 100 "Il faut exactement 100 objets F2P."
@assert length(unique(x.id for x in F2P_ITEMS_100)) == 100 "Tous les IDs doivent être uniques."

end # module
