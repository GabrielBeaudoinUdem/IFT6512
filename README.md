# IFT6512 — Programmation stochastique appliquée au Grand Exchange d'Old School RuneScape

Le *Grand Exchange* d'*Old School RuneScape* est une bourse virtuelle centralisée où des centaines de milliers de joueurs actifs s'échangent librement des objets selon les lois de l'offre et de la demande. Ce projet modélise le problème d'allocation de portefeuille d'un négociant soumis à des limites de transactions simultanées ($K=3$ cases), des quotas d'achat par fenêtre de 4 heures ($L_i$) et une taxe sur les ventes ($2\,\%$). Nous formulons et résolvons un programme linéaire mixte stochastique à deux étapes (MILP) intégrant une mesure d'aversion au risque ($\text{CVaR}_{0{,}95}$), calibré sur un historique d'un an de données quotidiennes réelles issues de l'API publique de l'*OSRS Wiki*. Les expériences numériques montrent que la politique stochastique neutre au risque ($\text{RP}$) maximise l'espérance de profit et la valeur liquidative cumulée hors-échantillon, tandis que la variante $\text{CVaR}$ réduit fortement le risque de blocage des cases et stabilise la trajectoire quotidienne.

---

## Reproduction des Expériences

### Prérequis
* [Julia](https://julialang.org/) version $\ge 1.10$ (testé sous **Julia 1.13.2** sur macOS Apple Silicon M4 ; `Project.toml` définit les bornes `[compat]` exactes et reste compatible avec toute installation standard Julia $\ge 1.10$).
* Packages principaux (installés automatiquement via `Pkg.instantiate()`) : `JuMP`, `HiGHS`, `CSV`, `DataFrames`, `HTTP`, `JSON3`, `Plots`, `StatsPlots`.

### Étapes d'exécution

1. **Installer les dépendances du projet :**
   ```bash
   julia --project=. -e 'using Pkg; Pkg.instantiate()'
   ```
   *(En cas d'incompatibilité du format `Manifest.toml` sur une version antérieure comme Julia `1.10`, exécuter `julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'`.)*

2. **Lancer l'ensemble des expériences et générer tous les résultats ($\approx 7$ à $10$ minutes en mode multi-cœurs) :**
   ```bash
   julia --project=. run_all.jl
   ```

   **Options en ligne de commande pour `run_all.jl` :**
   * *(Par défaut)* : Détecte automatiquement les machines multi-cœurs ($\ge 4$ cœurs, $\ge 16$ Go RAM, macOS/Linux/Windows) pour activer `--threads=auto -O3` et utilise les données locales figées dans `data/` (graine `Random.seed!(6512)`).
   * `--fast` : Force le mode accéléré multi-cœurs (`--threads=auto -O3`) sur toute machine (utile sur un poste Linux/Windows à plus faible mémoire pour reproduire le benchmark parallèle du Tableau 3).
   * `--base` : Force l'exécution séquentielle standard sur un seul cœur (`1 thread`) pour une compatibilité universelle.
   * `--refresh` : Réinterroge en direct l'API publique de l'*OSRS Wiki* (`https://prices.runescape.wiki/api/v1/osrs`) à l'étape 01 avant d'exécuter le pipeline. **Attention :** l'API ne renvoie qu'une fenêtre glissante des 365 derniers jours ; `--refresh` écrase les fichiers CSV figés dans `data/` et modifie donc les résultats numériques par rapport aux rapports remis.

3. **(Optionnel) Exécuter chaque script individuellement :**
   ```bash
   julia --project=. src/01_fetch_data.jl               # Données et statistiques descriptives (Tableau 1)
   julia --project=. src/03_metrics_vss_evpi.jl         # Métriques EV, EEV, RP, WS, VSS, EVPI (Tableau 2)
   julia --project=. --threads=auto src/04_convergence_saa_benders.jl  # L-Shaped (parallèle vs 1 thread) et SAA (Fig. 1a, 1b, Tab. 3)
   julia --project=. src/05_cvar_frontier.jl            # Frontière Rendement-CVaR, sensibilité spot et catégories (Fig. 2a, 2b, Tab. 4)
   julia --project=. src/06_rolling_backtest.jl         # Backtest glissant 29 j complets et sensibilités (Fig. 3a, 3b, Tab. 5, 6)
   julia --project=. src/07_diagnostics.jl              # Diagnostics statistiques, écarts LP/MIP, marges 29 j, Bond et SAA
   julia --project=. src/08_bond_price.jl               # Série figée de l'Old School Bond (ID 13190 -> data/bond_13190.csv)
   ```

---

## Correspondance entre Scripts, Tableaux et Figures des Rapports

| Script Julia | Rôle et méthodologie | Tableaux générés (`results/tables/`) | Figures générées (`results/figures/`) | Référence dans les rapports | Temps approx. |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `src/00_config.jl` | Configuration globale, hyperparamètres ($B, K, m_{\text{cycles}}, \gamma, \kappa_i$), graine `6512` et catalogue des $M=100$ objets F2P | — | — | Sections 2 et 3 (Rapports intermédiaire et final) | $< 1\text{ s}$ |
| `src/01_fetch_data.jl` | Lecture/extraction API OSRS Wiki, séparation entraînement ($335$ j., $334$ scénarios) / test ($30$ j.) et statistiques par catégorie | `tab1_sector_summary.tex` | — | **Tableau 1** (Section 2, Rapports intermédiaire et final) | $\approx 3\text{ s}$ (local) |
| `src/02_model_smilp.jl` | Constructeurs JuMP/HiGHS : Forme Extensive ($\text{RP}/\text{CVaR}$), $\text{EV}$, $\text{EEV}$, $\text{WS}$ et solveur L-Shaped réutilisable (unicoupe/multicoupe, borne top-$K$ et amorçage LP) | — | — | Sections 3 et 5 (Formulation MILP et L-Shaped) | Module inclus |
| `src/03_metrics_vss_evpi.jl` | Résolution de référence ($N=334$), chaîne $\text{EEV} \le \text{RP} \le \text{WS}$, $\text{VSS}$ et $\text{EVPI}$ | `tab2_vss_evpi.tex` | — | **Tableau 2** (Section 5 inter. / Section 4 final) | $\approx 25\text{ s}$ |
| `src/04_convergence_saa_benders.jl` | Benchmark L-Shaped (unicoupe et multicoupe, 1 thread et multi-threads), écart LP/MIP ($2^{\text{e}}$ étage) et convergence SAA ($R=20$ réplications, Mak et al. 1999) | `tab3_benders_benchmark.tex` | `fig2_benders_convergence.pdf`<br>`fig1_saa_convergence.pdf` | **Tableau 3**, **Figure 1(a)** (`fig2`) et **Figure 1(b)** (`fig1`) (Section 5 final) | $\approx 2\text{ min}$ |
| `src/05_cvar_frontier.jl` | Balayage paramétrique $\lambda \in [0{,}00\,; 0{,}95]$ via L-Shaped, sensibilité ex-post au cours spot, frontière $\mathbb{E}[\Psi]$–$\text{CVaR}_{0{,}95}$ et répartition du budget $B$ | `tab4_cvar_portfolios.tex` | `fig3_cvar_efficient_frontier.pdf`<br>`fig4_sector_allocation_bars.pdf` | **Tableau 4**, **Figure 2(a)** (`fig3`) et **Figure 2(b)** (`fig4`) (Section 6 final) | $\approx 1\text{ min}$ |
| `src/06_rolling_backtest.jl` | Backtest dynamique hors-échantillon via L-Shaped ($29$ j complets, 4 politiques, tests bilatéraux $t$ / AR(1) / Wilcoxon, décomposition PnL runes), sensibilités ($K, B, m_{\text{cycles}}, \kappa$), friction $+1\text{ GP}$ et paramètres postulés ($\delta_{\text{rate}}, \gamma, q_{\text{short}}$) | `tab5_backtest_performance.tex`<br>`tab6_budget_regimes.tex` | `fig5_backtest_nav_30d.pdf`<br>`fig6_sensitivity_4panels.pdf` | **Tableaux 5 et 6**, **Figure 3(a)** (`fig5`) et **Figure 3(b)** (`fig6`) (Section 7 final) | $\approx 6\text{ min}$ |
| `src/07_diagnostics.jl` | Diagnostics descriptifs, décomposition conditionnelle, vérification LP/MIP étendue ($\lambda > 0$, $B=25\,\text{M}$, $\gamma = 0$), marges 29 j, Bond 13190, exemptions fiscales et détail SAA | — | — | Sections 2, 3.5, 4, 5.2, 6 et 7 (traçabilité numérique) | $\approx 2\text{ min}$ |
| `src/08_bond_price.jl` | Lecture/extraction ponctuelle du cours de l'*Old School Bond* (ID `13190`), figé dans `data/bond_13190.csv` | — | — | Section 7.2 (rentabilité de l'abonnement) | $< 2\text{ s}$ |

---

## Arborescence des Fichiers

* `data/` : Données historiques figées (`timeseries_raw_365d.csv`, `scenarios_train_334.csv`, `test_30d.csv`, `mapping_f2p_100.csv`, `bond_13190.csv`).
* `src/` : Scripts Julia modulaires numérotés de `00` à `08`.
* `results/tables/` : Tableaux LaTeX (`tab1` à `tab6`) directement importés dans les rapports via `\input{...}`.
* `results/figures/` : Graphiques vectoriels PDF (`fig1` à `fig6`) directement inclus dans `rapport_final.tex`.
