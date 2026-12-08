*==============================================================================*
*  SWISSDOX – Analyse de la critique envers l'administration publique suisse   *
*  Corpus : presse DE/FR 2000–2025, classification STANCE (Apertus-8B)          *
*  Fichier source : SWISSDOX_STANCE_2000_2025.csv                               *
*                   (pipeline : step1 job 20002641 → step2 job 20091999 →       *
*                    step3a array 20314274 → step3b merge job 20315273)         *
*==============================================================================*

clear all
set more off
set maxvar 10000
capture set scheme stcolor          // Stata 18+ ; sinon schéma par défaut

*------------------------------------------------------------------------------*
* 0. Chemins
*------------------------------------------------------------------------------*
global ROOT    "/Users/maximekaiser/Documents/RESULTS_SWISSDOX"
global DATA    "$ROOT/SWISSDOX_STANCE_2000_2025.csv"
global DTA     "$ROOT/SWISSDOX_STANCE_2000_2025.dta"
global OUT     "$ROOT/output"
global GR      "$OUT/graphs"
global TAB     "$OUT/tables"
cd "$ROOT"
capture mkdir "$OUT"
capture mkdir "$GR"
capture mkdir "$TAB"

*------------------------------------------------------------------------------*
* 1. Import du fichier de résultats
*    - UTF-8 avec BOM ; certains champs contiennent des retours à la ligne
*      entre guillemets → bindquotes(strict) + maxquotedrows(unlimited)
*    - tout est importé en texte, les colonnes numériques sont converties après
*    (Une fois le .dta créé, cette section peut être sautée : aller en section 4.)
*------------------------------------------------------------------------------*
*    - case(preserve) : garde les noms de colonnes tels quels (STANCE en
*      majuscules) ; sans cette option, Stata met tout en minuscules.
import delimited using "$DATA", varnames(1) encoding("utf-8") case(preserve) ///
    bindquotes(strict) maxquotedrows(unlimited) stringcols(_all) clear

* Le BOM UTF-8 peut coller au nom de la 1re variable
capture rename ïsentence_id sentence_id

* Colonnes lourdes, inutiles pour l'analyse
drop lead raw_response

* Numériques
destring sentence_id char_count, replace

* Date de publication (texte AAAA-MM-JJ → date Stata)
gen date = date(pubtime, "YMD")
format date %td
gen year    = year(date)
gen quarter = qofd(date)
format quarter %tq
gen month   = mofd(date)
format month %tm

*------------------------------------------------------------------------------*
* 2. Contrôles rapides (attendu : 716 611 lignes, 346 767 articles)
*------------------------------------------------------------------------------*
count
bysort article_id: gen byte first_in_article = (_n == 1)
count if first_in_article
tab STANCE, missing
tab type
tab sub_type
tab language

* 190 lignes sans STANCE (réponse du modèle illisible)
gen byte stance_ok = !missing(STANCE)

*------------------------------------------------------------------------------*
* 3. Sauvegarde au format Stata (chargement plus rapide ensuite : use "$DTA")
*------------------------------------------------------------------------------*
compress
save "$DTA", replace

*==============================================================================*
*  ANALYSES
*==============================================================================*

*------------------------------------------------------------------------------*
* 4. Préparation commune aux figures
*------------------------------------------------------------------------------*
use "$DTA", clear

* Période 2000–2025. Les 5 lignes datées du 31.12.1999 sont des articles du
* 1er janvier 2000, décalés d'un jour par la conversion UTC du step 1.
replace year = 2000 if year == 1999
keep if inrange(year, 2000, 2025)

* Une ligne = une mention (une phrase × une entité)
gen byte mention = 1
gen byte crit    = (STANCE == "CRITICISM")
* NB : les 190 mentions sans STANCE comptent comme mentions (figures 1, 2 et
* dénominateur de 3B) mais pas comme critiques.

* Catégorie : Generic / Specific
gen cat = cond(type == "generic", "Generic", "Specific")

* Sous-catégories
*   Generic  : bureaucracy vs Public Admin
*   Specific : les 7 départements. Les offices / unités administratives sont
*              déjà rattachés à leur département parent dans sub_type : leurs
*              mentions s'ajoutent donc automatiquement à celles du département.
gen subcat = ""
replace subcat = "Bureaucracy"            if sub_type == "bureaucracy"
replace subcat = "Public administration"  if sub_type == "Public Admin"
replace subcat = "FDFA (EDA/DFAE)"        if sub_type == "EDA/DFAE"
replace subcat = "FDHA (EDI/DFI)"         if sub_type == "EDI/DFI"
replace subcat = "FDJP (EJPD/DFJP)"       if sub_type == "EJPD/DFJP"
replace subcat = "DDPS (VBS/DDPS)"        if sub_type == "VBS/DDPS"
replace subcat = "FDF (EFD/DFF)"          if sub_type == "EFD/DFF"
replace subcat = "EAER (WBF/DEFR)"        if sub_type == "WBF/DEFR"
replace subcat = "DETEC (UVEK/DETEC)"     if sub_type == "UVEK/DETEC"
assert subcat != ""                                   // aucune catégorie oubliée
quietly levelsof subcat if cat == "Generic"
assert r(r) == 2
quietly levelsof subcat if cat == "Specific"
assert r(r) == 7

tab subcat cat

*------------------------------------------------------------------------------*
* Figure 1 – Evolution of total mentions
*   M_t = toutes les mentions de l'année t (Generic + Specific, tous STANCE)
*------------------------------------------------------------------------------*
preserve
    collapse (sum) M = mention, by(year)
    export delimited year M using "$TAB/fig1_total_mentions.csv", replace

    twoway line M year, lwidth(medthick)                                   ///
        xlabel(2000(5)2025) ylabel(, format(%9.0fc) angle(0))              ///
        xtitle("Year") ytitle("Total number of mentions")                  ///
        title("Figure 1 – Evolution of total mentions")
    graph export "$GR/fig1_total_mentions.png", replace width(2400)
restore

*------------------------------------------------------------------------------*
* Figure 2 – Generic vs. Specific mentions (index 2000 = 100)
*   I_{c,t} = M_{c,t} / M_{c,2000} × 100
* Figure 3A – Generic vs. Specific criticism (index 2000 = 100)
*   I^crit_{c,t} = C_{c,t} / C_{c,2000} × 100
* Figure 3B – Share of critical mentions
*   P_{c,t} = C_{c,t} / M_{c,t} × 100
*------------------------------------------------------------------------------*
preserve
    collapse (sum) M = mention C = crit, by(year cat)

    egen M2000 = max(cond(year == 2000, M, .)), by(cat)
    egen C2000 = max(cond(year == 2000, C, .)), by(cat)
    gen I_mentions = M / M2000 * 100              // Figure 2
    gen I_crit     = C / C2000 * 100              // Figure 3A
    gen P_crit     = C / M * 100                  // Figure 3B

    export delimited year cat M C I_mentions I_crit P_crit ///
        using "$TAB/fig2_fig3_generic_specific.csv", replace

    * Figure 2
    twoway (line I_mentions year if cat == "Generic",  lwidth(medthick))   ///
           (line I_mentions year if cat == "Specific", lwidth(medthick)),  ///
        yline(100, lpattern(dash) lcolor(gs10))                            ///
        legend(order(1 "Generic" 2 "Specific") rows(1) pos(6))             ///
        xlabel(2000(5)2025) ylabel(, angle(0))                             ///
        xtitle("Year") ytitle("Mentions index (2000 = 100)")               ///
        title("Figure 2 – Generic vs. Specific mentions")
    graph export "$GR/fig2_mentions_index.png", replace width(2400)

    * Figure 3A
    twoway (line I_crit year if cat == "Generic",  lwidth(medthick))       ///
           (line I_crit year if cat == "Specific", lwidth(medthick)),      ///
        yline(100, lpattern(dash) lcolor(gs10))                            ///
        legend(order(1 "Generic" 2 "Specific") rows(1) pos(6))             ///
        xlabel(2000(5)2025) ylabel(, angle(0))                             ///
        xtitle("Year") ytitle("Criticism index (2000 = 100)")              ///
        title("Figure 3A – Generic vs. Specific criticism")
    graph export "$GR/fig3A_criticism_index.png", replace width(2400)

    * Figure 3B
    twoway (line P_crit year if cat == "Generic",  lwidth(medthick))       ///
           (line P_crit year if cat == "Specific", lwidth(medthick)),      ///
        legend(order(1 "Generic" 2 "Specific") rows(1) pos(6))             ///
        xlabel(2000(5)2025) ylabel(, angle(0) format(%3.0f))               ///
        xtitle("Year") ytitle("Share of critical mentions (%)")            ///
        title("Figure 3B – Share of critical mentions")
    graph export "$GR/fig3B_criticism_share.png", replace width(2400)
restore

*------------------------------------------------------------------------------*
* Figures 4A/4B/4C (Generic) et 5A/5B/5C (Specific) – décomposition de la critique
*   A : K_{k,t} = C_{k,t} / C_{cat,2000} × 100  (aires empilées ;
*       la somme des sous-catégories = indice de la figure 3A)
*   B : S_{k,t} = C_{k,t} / C_{cat,t}    × 100  (aires empilées à 100 %)
*   C : R_{k,t} = C_{k,t} / C_{k,2000}   × 100  (une courbe par sous-catégorie,
*       indice calculé indépendamment pour chaque sous-catégorie)
*   Couleurs : chaque sous-catégorie garde la même couleur dans A, B et C
*   (palette Okabe-Ito, lisible pour les daltoniens).
*   Les deux contrôles « somme = indice 3A » et « somme = 100 % » sont vérifiés
*   par assert : le do-file s'arrête si l'un d'eux échoue.
*------------------------------------------------------------------------------*
capture program drop decomp_criticism
program define decomp_criticism
    syntax , CAT(string) FIG(string)

    preserve
    keep if cat == "`cat'"
    collapse (sum) C = crit M = mention, by(year subcat)
    fillin year subcat                       // année sans critique → 0
    replace C = 0 if _fillin
    replace M = 0 if _fillin
    drop _fillin

    bysort year: egen Ctot = total(C)        // C_{cat,t}
    quietly summarize Ctot if year == 2000, meanonly
    local base = r(mean)                     // C_{cat,2000}

    gen double K = C / `base' * 100          // contribution à l'indice (A)
    gen double S = C / Ctot  * 100           // part dans l'année (B)
    gen double I = Ctot / `base' * 100       // indice de la figure 3A

    * Indice propre à chaque sous-catégorie (C)
    bysort subcat: egen double C2000 = max(cond(year == 2000, C, .))
    assert C2000 > 0 & !missing(C2000)       // pas de division par zéro
    gen double R = C / C2000 * 100

    * Classification de la pression (D) : écart à la tendance linéaire propre
    * à chaque sous-catégorie. OLS de l'indice R (2000 = 100) sur l'année,
    * 2000–2025 ; résidu e = R − R̂ ; σ = erreur-type résiduelle de la
    * régression, sqrt(Σe²/(N−2)) ; z = e/σ ; seuils ±$PRESS_K σ
    egen int g = group(subcat)
    gen double Ihat = .
    gen double sig  = .
    quietly summarize g, meanonly
    forvalues q = 1/`r(max)' {
        quietly regress R year if g == `q'
        quietly predict double _xb if g == `q', xb
        quietly replace Ihat = _xb if g == `q'
        quietly replace sig  = e(rmse) if g == `q'
        drop _xb
    }
    gen double e = R - Ihat
    gen double z = e / sig
    gen byte cls = cond(z < -$PRESS_K, 1, cond(z > $PRESS_K, 3, 2))
    label define pcls 1 "Below expected pressure" 2 "Routine scrutiny" ///
        3 "Peak pressure", replace
    label values cls pcls
    decode cls, gen(classification)
    sort subcat year
    export delimited year subcat C R Ihat e sig z classification ///
        using "$TAB/Table_`fig'D_`cat'_pressure_classification.csv", replace
    display as text _n "Figure `fig'D – années hors routine (|z| > $PRESS_K) :"
    list subcat year R Ihat e z classification if cls != 2, noobs sepby(subcat)

    * Contrôles
    bysort year: egen double sumK = total(K)
    bysort year: egen double sumS = total(S)
    assert abs(sumK - I)   < 1e-6
    assert abs(sumS - 100) < 1e-6

    export delimited year subcat C Ctot K S I C2000 R M Ihat e sig z cls ///
        using "$TAB/fig`fig'_`cat'_criticism_decomposition.csv", replace

    * Format large pour les aires empilées
    encode subcat, gen(k)
    quietly levelsof k, local(ks)
    foreach j of local ks {
        local lab`j' : label k `j'
    }

    * Figure D – indice de la figure C + marqueurs de pression
    *   hauteur des courbes = indice C (inchangé) ; couleur des points =
    *   écart à la tendance linéaire propre à la sous-catégorie (±$PRESS_K σ)
    local col1 "0 114 178"
    local col2 "230 159 0"
    local col3 "0 158 115"
    local col4 "204 121 167"
    local col5 "86 180 233"
    local col6 "213 94 0"
    local col7 "90 90 90"
    local plotD ""
    local legD  ""
    foreach j of local ks {
        local plotD `"`plotD' (line R year if k == `j', lwidth(medthick) lcolor("`col`j''"))"'
        local legD  `"`legD' `j' "`lab`j''""'
    }
    local nk : word count `ks'
    local m1 = `nk' + 1
    local m2 = `nk' + 2
    local m3 = `nk' + 3
    twoway `plotD'                                                         ///
        (scatter R year if cls == 1, msymbol(O) msize(small)               ///
            mfcolor(gs10) mlcolor(black) mlwidth(vthin))                   ///
        (scatter R year if cls == 2, msymbol(O) msize(small)               ///
            mfcolor("0 90 200") mlcolor(black) mlwidth(vthin))             ///
        (scatter R year if cls == 3, msymbol(O) msize(medium)              ///
            mfcolor("215 48 39") mlcolor(black) mlwidth(vthin)),           ///
        yline(100, lpattern(dash) lcolor(gs8))                             ///
        legend(order(`legD'                                                ///
            `m1' "Below expected pressure (residual < −$PRESS_K σ)"        ///
            `m2' "Routine scrutiny (within ±$PRESS_K σ)"                   ///
            `m3' "Peak pressure (residual > +$PRESS_K σ)")                 ///
            cols(1) pos(3) size(vsmall))                                   ///
        xlabel(2000(5)2025) ylabel(, angle(0))                             ///
        xtitle("Year") ytitle("Criticism index (2000 = 100)")              ///
        title("Figure `fig'D – `cat' criticism: deviations from linear trend") ///
        note("Line height: critical mentions index (2000 = 100). Marker colour: deviation from the category-specific linear trend," ///
             "classified using ±$PRESS_K residual standard deviations.", size(vsmall))
    graph export "$GR/Figure_`fig'D_`cat'_Critical_Intensity.png", replace width(2400)

    keep year k K S R
    reshape wide K S R, i(year) j(k)

    * Palette fixe : la j-ème sous-catégorie (ordre alphabétique) a toujours
    * la même couleur dans les figures A, B et C
    local col1 "0 114 178"      // bleu
    local col2 "230 159 0"      // orange
    local col3 "0 158 115"      // vert
    local col4 "204 121 167"    // rose
    local col5 "86 180 233"     // bleu ciel
    local col6 "213 94 0"       // vermillon
    local col7 "90 90 90"       // gris foncé

    gen double cK0 = 0
    gen double cS0 = 0
    local plotK ""
    local plotS ""
    local plotR ""
    local leg   ""
    local prev  0
    foreach j of local ks {
        gen double cK`j' = cK`prev' + K`j'
        gen double cS`j' = cS`prev' + S`j'
        local plotK `"`plotK' (rarea cK`prev' cK`j' year, lwidth(none) fcolor("`col`j''"))"'
        local plotS `"`plotS' (rarea cS`prev' cS`j' year, lwidth(none) fcolor("`col`j''"))"'
        local plotR `"`plotR' (line R`j' year, lwidth(medthick) lcolor("`col`j''"))"'
        local leg   `"`leg' `j' "`lab`j''""'
        local prev  `j'
    }

    * Figure A – contributions
    twoway `plotK',                                                        ///
        legend(order(`leg') cols(1) pos(3) size(small))                    ///
        xlabel(2000(5)2025) ylabel(, angle(0))                             ///
        xtitle("Year")                                                     ///
        ytitle("Contribution to `cat' criticism index (2000 = 100)")       ///
        title("Figure `fig'A – Contributions to `cat' criticism growth")
    graph export "$GR/fig`fig'A_`cat'_criticism_contributions.png", replace width(2400)

    * Figure B – composition (100 %)
    twoway `plotS',                                                        ///
        legend(order(`leg') cols(1) pos(3) size(small))                    ///
        xlabel(2000(5)2025) ylabel(0(20)100, angle(0))                     ///
        xtitle("Year") ytitle("Share of `cat' criticism (%)")              ///
        title("Figure `fig'B – Composition of `cat' criticism")
    graph export "$GR/fig`fig'B_`cat'_criticism_composition.png", replace width(2400)

    * Figure C – croissance relative par sous-catégorie (base 100 propre)
    local by = cond("`cat'" == "Generic", "keyword type", "department")
    twoway `plotR',                                                        ///
        yline(100, lpattern(dash) lcolor(gs8))                             ///
        legend(order(`leg') cols(1) pos(3) size(small))                    ///
        xlabel(2000(5)2025) ylabel(, angle(0))                             ///
        xtitle("Year") ytitle("Criticism index (2000 = 100)")              ///
        title("Figure `fig'C – Relative growth of `cat' criticism by `by'")
    graph export "$GR/fig`fig'C_`cat'_criticism_relative_growth.png", replace width(2400)

    restore
end

*------------------------------------------------------------------------------*
* Figures 4D / 5D – classification de la pression par écart à la tendance
*   Pour chacune des 9 sous-catégories : OLS de l'indice de critique
*   (2000 = 100) sur l'année, 2000–2025 ; résidu e = indice observé − prédit ;
*   σ = erreur-type résiduelle propre à la sous-catégorie.
*   Below expected pressure : e < −kσ ; Routine scrutiny : |e| ≤ kσ ;
*   Peak pressure : e > +kσ. Toutes les années sont classées (2000 inclus).
*   k = 2 (exploratoire, modifiable ici). Il s'agit d'écarts au niveau de
*   critique attendu, pas d'une mesure directe de la pression politique.
*   Tableaux : $TAB/Table_4D_Generic_pressure_classification.csv et
*              $TAB/Table_5D_Specific_pressure_classification.csv
*------------------------------------------------------------------------------*
global PRESS_K 2

* Figures 4A / 4B / 4C / 4D – Generic : Bureaucracy vs Public administration
decomp_criticism, cat(Generic) fig(4)

* Figures 5A / 5B / 5C / 5D – Specific : les 7 départements (offices inclus)
decomp_criticism, cat(Specific) fig(5)

*==============================================================================*
*  PARTIE 2 – PRESSE × PARLEMENT                                                *
*  Interventions parlementaires (Motion, Postulat, Interpellation, Fragestunde) *
*  Fichier : swissparl_businesses_2000_2025.csv (48 235 objets, 2000–2025)      *
*  Unité d'analyse : département (7) × année (26) = 182 observations            *
*                    et département × session ordinaire (104) = 728 obs.        *
*  Presse : mentions Specific (offices rattachés à leur département)            *
*  NB : cette partie utilise les données préparées en mémoire par la partie 1   *
*       (section 4) : lancer le do-file en entier.                              *
*==============================================================================*
global PARL  "$ROOT/swissparl_businesses_2000_2025.csv"
global PANEL "$ROOT/SWISSDOX_PARL_PANEL.dta"

* 0 = toutes les interventions ; 1 = sans les questions de l'heure des
* questions (« Fragestunde. Frage », un tiers du fichier)
global EXCL_FRAGESTUNDE 0

* Même palette que les figures 5A/5B/5C (ordre alphabétique des départements)
local col1 "0 114 178"
local col2 "230 159 0"
local col3 "0 158 115"
local col4 "204 121 167"
local col5 "86 180 233"
local col6 "213 94 0"
local col7 "90 90 90"
* Couleurs fixes pour les figures 7, 9 et R2 : presse vs parlement
local colMedia "178 24 43"
local colParl  "33 102 172"

*------------------------------------------------------------------------------*
* P1. Panel presse : mentions M et critiques C par département et année
*------------------------------------------------------------------------------*
preserve
keep if cat == "Specific"
collapse (sum) M = mention C = crit, by(year subcat)
fillin year subcat
replace M = 0 if _fillin
replace C = 0 if _fillin
drop _fillin
tempfile media
save `media'
restore

*------------------------------------------------------------------------------*
* P2. Panel parlement : interventions P par département et année
*   - date : SubmissionDate (date de dépôt), « 2000-01-28 00:00:00+00:00 »
*   - département : ResponsibleDepartmentAbbreviation (sigles allemands
*     actuels sur toute la période ; WBF = ex-EVD). Ce nom fait 33 caractères,
*     trop long pour Stata : la variable est retrouvée par son libellé.
*   - BK, Parl, AB-BA, BGer et vides (≈ 2 %) : hors des 7 départements, exclus
*------------------------------------------------------------------------------*
preserve
import delimited using "$PARL", varnames(1) encoding("utf-8") case(preserve) ///
    bindquotes(strict) maxquotedrows(unlimited) stringcols(_all) clear
local deptvar ""
foreach v of varlist _all {
    local l : variable label `v'
    if strpos("`v' `l'", "ResponsibleDepartment") local deptvar `v'
}
assert "`deptvar'" != ""
rename `deptvar' dept
keep ID SubmissionDate BusinessTypeName dept
isid ID
gen year = year(date(substr(SubmissionDate, 1, 10), "YMD"))
assert !missing(year)
keep if inrange(year, 2000, 2025)
if $EXCL_FRAGESTUNDE == 1 drop if BusinessTypeName == "Fragestunde. Frage"
tab BusinessTypeName
tab dept, missing

gen subcat = ""
replace subcat = "FDFA (EDA/DFAE)"    if dept == "EDA"
replace subcat = "FDHA (EDI/DFI)"     if dept == "EDI"
replace subcat = "FDJP (EJPD/DFJP)"   if dept == "EJPD"
replace subcat = "DDPS (VBS/DDPS)"    if dept == "VBS"
replace subcat = "FDF (EFD/DFF)"      if dept == "EFD"
replace subcat = "EAER (WBF/DEFR)"    if dept == "WBF"
replace subcat = "DETEC (UVEK/DETEC)" if dept == "UVEK"
tab dept if subcat == "", missing     // objets exclus
keep if subcat != ""

* Objets individuels avec leur date de dépôt (pour le panel par session, P4)
gen date = date(substr(SubmissionDate, 1, 10), "YMD")
format date %td
tempfile parlitems
save `parlitems'

gen byte P = 1
collapse (sum) P, by(year subcat)
fillin year subcat
replace P = 0 if _fillin
drop _fillin
tempfile parl
save `parl'
restore

*------------------------------------------------------------------------------*
* P3. Fusion presse × parlement et variables dérivées
*------------------------------------------------------------------------------*
preserve
use `media', clear
merge 1:1 year subcat using `parl'
assert _merge == 3                    // 7 départements × 26 ans des deux côtés
drop _merge
assert _N == 7 * 26

encode subcat, gen(d)                 // même ordre alphabétique que fig. 5
xtset d year

gen double lnC = ln(1 + C)
gen double lnM = ln(1 + M)
assert M > 0
gen double R   = C / M                // part de mentions critiques
gen double dC  = ln(1 + C) - ln(1 + L.C)   // variations annuelles (fig. 8)
gen double dP  = ln(1 + P) - ln(1 + L.P)

label variable M   "Media mentions (Specific)"
label variable C   "Critical media mentions"
label variable P   "Parliamentary interventions"
label variable lnC "ln(1 + C)"
label variable lnM "ln(1 + M)"
label variable R   "Share of critical mentions C/M"
label variable dC  "Δ ln(1 + C)"
label variable dP  "Δ ln(1 + P)"

compress
save "$PANEL", replace
export delimited year subcat M C R P lnC lnM dC dP ///
    using "$TAB/panel_media_parliament.csv", replace
restore

*------------------------------------------------------------------------------*
* P4. Panel par session ordinaire (département × session)
*   Dates officielles : swissparl_sessions_1999_2026.csv (parlament.ch,
*   « Frühere Sessionen » ; Sommersession 2024 corrigée au 14.06.2024).
*   - Wintersession 1999 = session s−1 de la Frühjahrssession 2000.
*   - Fenêtre pré-session de s : du lendemain de la fin de s−1 à la veille
*     du début de s (dates de session exclues).
*   - Fenêtre post-session de s = fenêtre pré-session de s+1 (pas de
*     chevauchement entre fenêtres presse et sessions).
*   - P_{d,s} : interventions déposées entre le premier et le dernier jour de
*     la session s. Les dépôts hors sessions ordinaires (≈ 8 % : sessions
*     spéciales, commissions hors session) ne sont pas comptés.
*   - Couverture presse : 01.01.2000–31.12.2025. La fenêtre avant la
*     Frühjahrssession 2000 commence donc le 01.01.2000 ; N_s ne compte que
*     les jours couverts. La post-fenêtre de la Wintersession 2025 serait
*     tronquée (12 jours) : elle est laissée manquante.
*   - Panel : 104 sessions (Frühjahr 2000 … Winter 2025) × 7 = 728 obs.
*------------------------------------------------------------------------------*
global SESS   "$ROOT/swissparl_sessions_1999_2026.csv"
global SPANEL "$ROOT/SWISSDOX_PARL_SESSION_PANEL.dta"

preserve
import delimited using "$SESS", varnames(1) encoding("utf-8") stringcols(_all) clear
gen sstart = date(start, "YMD")
gen send   = date(end,   "YMD")
format sstart send %td
destring year season_num, replace
sort sstart
assert !missing(sstart, send) & send >= sstart
assert sstart > send[_n-1] if _n > 1       // ordonnées, sans chevauchement
gen int k = _n
local ns = _N
forvalues s = 1/`ns' {
    local st`s' = sstart[`s']
    local en`s' = send[`s']
}
keep k session_name year season_num sstart send
tempfile sessions
save `sessions'

* Calendrier quotidien : session en cours (in_k) et fenêtre pré-session (pre_k)
clear
set obs `=`en`ns'' - `st1' + 1'
gen date = `st1' + _n - 1
format date %td
gen int in_k  = .
gen int pre_k = .
forvalues s = 1/`ns' {
    quietly replace in_k = `s' if inrange(date, `st`s'', `en`s'')
    if `s' > 1 {
        local p = `s' - 1
        quietly replace pre_k = `s' if date > `en`p'' & date < `st`s''
    }
}
gen byte covered = inrange(date, mdy(1, 1, 2000), mdy(12, 31, 2025))
tempfile calendar
save `calendar'

collapse (sum) Npre = covered, by(pre_k)     // jours couverts par fenêtre
drop if missing(pre_k)
rename pre_k k
tempfile ndays
save `ndays'
restore

* Presse : mentions et critiques par fenêtre pré-session
preserve
keep if cat == "Specific"
keep date subcat mention crit
merge m:1 date using `calendar', keep(match) keepusing(pre_k covered) nogenerate
keep if covered & !missing(pre_k)
collapse (sum) Mpre = mention Cpre = crit, by(pre_k subcat)
rename pre_k k
tempfile smedia
save `smedia'
restore

* Parlement : interventions déposées pendant chaque session
preserve
use `parlitems', clear
merge m:1 date using `calendar', keepusing(in_k) keep(master match) nogenerate
quietly count if missing(in_k)
local nout = r(N)
display as text "Interventions hors sessions ordinaires (exclues du panel par session) : " ///
    `nout' " sur " _N
keep if !missing(in_k)
gen byte P = 1
collapse (sum) P, by(in_k subcat)
rename in_k k
tempfile sparl
save `sparl'
restore

* Assemblage
preserve
use `smedia', clear
merge 1:1 k subcat using `sparl', nogenerate
fillin k subcat
foreach v in Mpre Cpre P {
    replace `v' = 0 if missing(`v')
}
drop _fillin
merge m:1 k using `sessions', keep(match) nogenerate
merge m:1 k using `ndays',    keep(match) nogenerate
keep if inrange(k, 2, `ns' - 1)            // Frühjahr 2000 … Winter 2025
assert _N == 7 * 104

encode subcat, gen(d)                       // même ordre que les figures 5–7
gen int sid = k - 1                         // 1 = Frühjahrssession 2000
xtset d sid
gen double lnP    = ln(1 + P)
gen double lnCpre = ln(1 + Cpre)
gen double lnMpre = ln(1 + Mpre)
gen double D      = Cpre / Npre             // critiques par jour avant s
gen double lnD    = ln(1 + D)
gen double lnNpre = ln(Npre)
gen double Rpre   = Cpre / Mpre             // manquant si Mpre = 0
count if Mpre == 0
gen double Cpost  = F.Cpre                  // critiques après s (avant s+1)
gen double Mpost  = F.Mpre                  // mentions après s (avant s+1)
gen double Rpost  = Cpost / Mpost           // part critique après s
* Dernière session (Winter 2025) : fenêtre post indisponible → manquant,
* jamais codé 0 ; exclue de S3 et S6
assert missing(Cpost, Mpost) if sid == 104
assert !missing(Cpost, Mpost) if sid < 104
* Législature (46e = Winter 1999 … Herbst 2003, 47e = Winter 2003 …) :
* cluster département × législature (49 clusters) pour S5
gen int legislature = 46 + floor((year + (season_num == 4) - 2000) / 4)
egen int dl = group(d legislature)
gen double xs     = year + (season_num - 1) / 4

label variable P      "Interventions during session s"
label variable Cpre   "Critical mentions, pre-session window"
label variable Mpre   "Media mentions, pre-session window"
label variable Npre   "Days in pre-session window (covered)"
label variable D      "Critical mentions per day, pre-session"
label variable Rpre   "Share of critical mentions, pre-session"
label variable Cpost  "Critical mentions, post-session window"
label variable Mpost  "Media mentions, post-session window"
label variable Rpost  "Share of critical mentions, post-session"

compress
save "$SPANEL", replace
export delimited k sid session_name year season_num sstart send subcat ///
    P Cpre Mpre Npre D Rpre Cpost Mpost Rpost legislature using "$TAB/panel_media_parliament_sessions.csv", replace
restore

*------------------------------------------------------------------------------*
* Figures 6A / 6B / 6C – Activité parlementaire par département
*   A : K_{d,t} = P_{d,t} / Σ_j P_{j,2000} × 100  (somme = indice global)
*   B : S_{d,t} = P_{d,t} / Σ_j P_{j,t}    × 100  (somme = 100 %)
*   C : I_{d,t} = P_{d,t} / P_{d,2000}     × 100
*------------------------------------------------------------------------------*
preserve
use "$PANEL", clear
bysort year: egen double Ptot = total(P)
quietly summarize Ptot if year == 2000, meanonly
local base = r(mean)
gen double K   = P / `base' * 100
gen double S   = P / Ptot * 100
gen double I   = Ptot / `base' * 100      // indice global d'activité
bysort d (year): assert year[1] == 2000 & P[1] > 0
bysort d (year): gen double Ip = P / P[1] * 100

bysort year: egen double sumK = total(K)
bysort year: egen double sumS = total(S)
assert abs(sumK - I)   < 1e-6
assert abs(sumS - 100) < 1e-6

export delimited year subcat P Ptot K S I Ip ///
    using "$TAB/fig6_parliament_decomposition.csv", replace

quietly levelsof d, local(ds)
foreach j of local ds {
    local lab`j' : label (d) `j'
}
keep year d K S Ip
reshape wide K S Ip, i(year) j(d)

gen double cK0 = 0
gen double cS0 = 0
local plotK ""
local plotS ""
local plotI ""
local leg   ""
local prev  0
foreach j of local ds {
    gen double cK`j' = cK`prev' + K`j'
    gen double cS`j' = cS`prev' + S`j'
    local plotK `"`plotK' (rarea cK`prev' cK`j' year, lwidth(none) fcolor("`col`j''"))"'
    local plotS `"`plotS' (rarea cS`prev' cS`j' year, lwidth(none) fcolor("`col`j''"))"'
    local plotI `"`plotI' (line Ip`j' year, lwidth(medthick) lcolor("`col`j''"))"'
    local leg   `"`leg' `j' "`lab`j''""'
    local prev  `j'
}

twoway `plotK',                                                            ///
    legend(order(`leg') cols(1) pos(3) size(small))                        ///
    xlabel(2000(5)2025) ylabel(, angle(0))                                 ///
    xtitle("Year") ytitle("Contribution to parliamentary activity index")  ///
    title("Figure 6A – Contributions to parliamentary activity growth")
graph export "$GR/fig6A_parliament_contributions.png", replace width(2400)

twoway `plotS',                                                            ///
    legend(order(`leg') cols(1) pos(3) size(small))                        ///
    xlabel(2000(5)2025) ylabel(0(20)100, angle(0))                         ///
    xtitle("Year") ytitle("Share of parliamentary activity (%)")           ///
    title("Figure 6B – Composition of parliamentary activity")
graph export "$GR/fig6B_parliament_composition.png", replace width(2400)

twoway `plotI',                                                            ///
    yline(100, lpattern(dash) lcolor(gs8))                                 ///
    legend(order(`leg') cols(1) pos(3) size(small))                        ///
    xlabel(2000(5)2025) ylabel(, angle(0))                                 ///
    xtitle("Year") ytitle("Parliamentary activity index (2000 = 100)")     ///
    title("Figure 6C – Relative growth of parliamentary activity by department")
graph export "$GR/fig6C_parliament_relative_growth.png", replace width(2400)
restore

*------------------------------------------------------------------------------*
* Figure 7 – Critique médiatique vs activité parlementaire (small multiples)
*   deux indices base 100 en 2000 par département ; même échelle Y partout
*------------------------------------------------------------------------------*
preserve
use "$PANEL", clear
bysort d (year): assert year[1] == 2000 & C[1] > 0 & P[1] > 0
bysort d (year): gen double IC = C / C[1] * 100
bysort d (year): gen double IP = P / P[1] * 100
export delimited year subcat C P IC IP using "$TAB/fig7_media_vs_parliament.csv", replace

twoway (line IC year, lwidth(medthick) lcolor("`colMedia'"))               ///
       (line IP year, lwidth(medthick) lcolor("`colParl'")),               ///
    by(subcat, cols(4) note("") legend(at(8) pos(0))                       ///
       title("Figure 7 – Media criticism vs. parliamentary activity by department", size(medium))) ///
    yline(100, lpattern(dash) lcolor(gs8))                                 ///
    legend(order(1 "Media criticism" 2 "Parliamentary activity") cols(1)) ///
    xlabel(2000(10)2020) ylabel(, angle(0))                                ///
    xtitle("Year") ytitle("Index (2000 = 100)")                            ///
    subtitle(, size(small))
graph export "$GR/fig7_media_vs_parliament.png", replace width(2400)
restore

*------------------------------------------------------------------------------*
* Figure 8 – Corrélations contemporaines presse–parlement (lag 0)
*   ΔC = ln(1+C_t) − ln(1+C_{t−1}) ; ΔP = ln(1+P_t) − ln(1+P_{t−1})
*   r de Pearson par département, N = 25 (2001–2025),
*   IC à 95 % par la transformation de Fisher, p du test t (N−2 ddl)
*------------------------------------------------------------------------------*
preserve
use "$PANEL", clear
xtset d year
quietly levelsof d, local(ds)
local nd : word count `ds'
tempname H
tempfile corrs
postfile `H' str40 subcat byte d double(r lo hi p) int N using `corrs'
local ylab ""
foreach j of local ds {
    local lab : label (d) `j'
    quietly correlate dC dP if d == `j'
    local r  = r(rho)
    local N  = r(N)
    local z  = atanh(`r')
    local se = 1 / sqrt(`N' - 3)
    local t  = `r' * sqrt((`N' - 2) / (1 - `r'^2))
    post `H' ("`lab'") (`j') (`r') (tanh(`z' - invnormal(.975) * `se')) ///
        (tanh(`z' + invnormal(.975) * `se')) (2 * ttail(`N' - 2, abs(`t'))) (`N')
    local yy = `nd' + 1 - `j'
    local ylab `"`ylab' `yy' "`lab' (N = `N')""'
}
postclose `H'
use `corrs', clear
list subcat r lo hi p N, noobs
export delimited using "$TAB/fig8_correlations_lag0.csv", replace

gen y = `nd' + 1 - d
local bars ""
foreach j of local ds {
    local bars `"`bars' (bar r y if d == `j', horizontal barwidth(0.7) fcolor("`col`j''") lwidth(none))"'
}
twoway `bars'                                                              ///
       (rcap lo hi y, horizontal lcolor(black) lwidth(medthin)),           ///
    xline(0, lcolor(black))                                                ///
    xscale(range(-1 1)) xlabel(-1(0.5)1, format(%3.1f))                    ///
    ylabel(`ylab', angle(0) noticks nogrid labsize(small))                 ///
    legend(off) xtitle("Pearson r (95% CI)") ytitle("")                    ///
    title("Figure 8 – Contemporary media–parliament correlations", size(medium)) ///
    subtitle("Annual log changes Δln(1+C) and Δln(1+P), 2001–2025", size(small))
graph export "$GR/fig8_correlations_lag0.png", replace width(2400)
restore

*==============================================================================*
*  RÉGRESSIONS                                                                 *
*  Toutes les estimations sont enregistrées dans                               *
*  $TAB/regressions_all.csv (une ligne par coefficient × méthode d'inférence) *
*  et les tableaux comparatifs dans $TAB/regressions_media_parliament.log.     *
*                                                                              *
*  Inférence (R3) : chaque modèle principal est estimé avec                    *
*   (1) erreurs-types robustes (Huber–White) – présentation principale ;       *
*   (2) erreurs-types groupées par département, valeurs critiques t(6)         *
*       (7 clusters seulement) ;                                               *
*   (3) wild cluster bootstrap (score bootstrap, poids de Webb, boottest),     *
*       recommandé quand le nombre de clusters est très petit.                 *
*  Coefficient β sur ln(1+X) : élasticité (+10 % de X ⇒ ≈ +β×10 % de Y).       *
*==============================================================================*
global BOOTREPS 9999
capture which boottest
if _rc {
    capture ssc install boottest
    capture which boottest
}
global HAS_BOOTTEST = (_rc == 0)
if $HAS_BOOTTEST == 0 display as error "boottest indisponible : (3) est sauté"

* Enregistre les coefficients de l'estimation courante
capture program drop post_model
program define post_model
    syntax , H(string) BLock(string) M(string) V(string) INF(string) ///
        Sample(string) [DF(integer 0)]
    foreach x of local v {
        capture local b = _b[`x']
        if _rc continue
        local se = _se[`x']
        if `df' > 0 {
            local q = invttail(`df', .025)
            local p = 2 * ttail(`df', abs(`b' / `se'))
        }
        else if "`e(cmd)'" == "regress" {
            local q = invttail(e(df_r), .025)
            local p = 2 * ttail(e(df_r), abs(`b' / `se'))
        }
        else {
            local q = invnormal(.975)
            local p = 2 * normal(-abs(`b' / `se'))
        }
        post `h' ("`block'") ("`m'") ("`x'") (`b') (`se') (`b' - `q' * `se') ///
            (`b' + `q' * `se') (`p') (e(N)) ("`inf'") ("`sample'")
    }
end

* Estime un modèle avec les trois méthodes d'inférence ; garde (1) en mémoire
capture program drop est3
program define est3
    syntax , H(string) BLock(string) M(string) V(string) Sample(string) ///
        Cmd(string asis) [BOOT(integer 1) OPTs(string asis)]
    display as text _n "{hline 78}" _n "`block' – `m' : `cmd', `opts'"
    `cmd', `opts' vce(robust)
    estimates store `m'
    post_model, h(`h') block(`block') m(`m') v(`v') inf("robust") sample(`sample')
    quietly `cmd', `opts' vce(cluster d)
    post_model, h(`h') block(`block') m(`m') v(`v') inf("cluster(d), t(6)") ///
        sample(`sample') df(6)
    if `boot' & $HAS_BOOTTEST {
        foreach x of local v {
            capture quietly boottest `x', weighttype(webb) reps($BOOTREPS) ///
                seed(20251113) nograph
            if _rc == 0 {
                local pb = r(p)
                local lo = .
                local hi = .
                capture matrix BCI = r(CI)
                if _rc == 0 {
                    local lo = BCI[1, 1]
                    local hi = BCI[1, colsof(BCI)]
                }
                post `h' ("`block'") ("`m'") ("`x'") (_b[`x']) (.) (`lo') (`hi') ///
                    (`pb') (e(N)) ("wild cluster bootstrap (Webb)") ("`sample'")
            }
        }
    }
    quietly estimates restore `m'
end

* Diagnostics R3 : surdispersion, autocorrélation des résidus, NB2
capture program drop r3diag
program define r3diag
    syntax , H(string) M(string) Y(string) V(string) Cmd(string asis) ///
        NBcmd(string asis) Sample(string)
    quietly `cmd'
    capture drop _mu _pr _pr2
    quietly predict double _mu, n
    quietly gen double _pr  = (`y' - _mu) / sqrt(_mu)
    quietly gen double _pr2 = _pr^2
    quietly summarize _pr2, meanonly
    local disp = r(sum) / (e(N) - e(df_m) - 1)
    display as text "`m' : dispersion de Pearson (chi2/ddl) = " %6.2f `disp'
    post `h' ("R3") ("`m'") ("disp") (`disp') (.) (.) (.) (.) (e(N)) ///
        ("Pearson chi2/df") ("`sample'")
    quietly regress _pr L._pr, vce(cluster d)
    display as text "`m' : AR(1) des résidus de Pearson, rho = " %6.3f _b[L._pr] ///
        "  (p, t(6) = " %5.3f 2 * ttail(6, abs(_b[L._pr] / _se[L._pr])) ")"
    post_model, h(`h') block(R3) m(`m'_ar1) v(L._pr) inf("cluster(d), t(6)") ///
        sample("Pearson residuals AR(1)") df(6)
    drop _mu _pr _pr2
    est3, h(`h') block(R3) m(`m'nb) v(`v') sample("NB2, FE dummies") cmd(`nbcmd')
    post `h' ("R3") ("`m'nb") ("alpha") (e(alpha)) (.) (.) (.) (.) (e(N)) ///
        ("NB2 overdispersion alpha") ("`sample'")
end

* Influence : ré-estimation en retirant chaque observation département-année
capture program drop influence
program define influence
    syntax , H(string) M(string) V(string) Cmd(string asis)
    quietly `cmd'
    foreach x of local v {
        local full_`x' = _b[`x']
    }
    sort obs
    quietly count
    local n = r(N)
    forvalues i = 1/`n' {
        quietly `cmd' if obs != `i'
        foreach x of local v {
            post `h' ("`m'") ("`x'") (`i') (year[`i']) (subcat[`i']) ///
                (`full_`x'') (_b[`x']) (`full_`x'' - _b[`x'])
        }
    }
end

*------------------------------------------------------------------------------*
* Données annuelles
*------------------------------------------------------------------------------*
preserve
use "$PANEL", clear
xtset d year
gen double lnP = ln(1 + P)
label variable lnP "ln(1 + P)"
gen int obs = _n

tempname RG
postfile `RG' str16 block str12 model str24 var double(b se lo hi p) long N ///
    str40 inference str40 sample using "$TAB/regressions_all.dta", replace

capture log close reg
log using "$TAB/regressions_media_parliament.log", text replace name(reg)

*--- Analyse 1 (= B1) et Analyse 2 : modèles annuels principaux ---------------*
est3, h(`RG') block(Annual) m(A1) v(lnC) sample("2000-2025") ///
    cmd(poisson P lnC i.d i.year)
est3, h(`RG') block(Annual) m(A2) v(lnM R) sample("2000-2025") ///
    cmd(poisson P lnM R i.d i.year)

*--- B2 : Parlement → presse (critiques comme variable dépendante) ------------*
est3, h(`RG') block(Bidirectional) m(B2) v(lnP) sample("2000-2025") ///
    cmd(poisson C lnP i.d i.year)

*--- R1 : sans 2020–2021 ----------------------------------------------------*
est3, h(`RG') block(R1) m(A1x) v(lnC) sample("excl. 2020-2021") ///
    cmd(poisson P lnC i.d i.year if !inrange(year, 2020, 2021))
est3, h(`RG') block(R1) m(A2x) v(lnM R) sample("excl. 2020-2021") ///
    cmd(poisson P lnM R i.d i.year if !inrange(year, 2020, 2021))
est3, h(`RG') block(R1) m(B2x) v(lnP) sample("excl. 2020-2021") ///
    cmd(poisson C lnP i.d i.year if !inrange(year, 2020, 2021))

*--- R3 : surdispersion, autocorrélation, spécification NB2 -----------------*
r3diag, h(`RG') m(A1) y(P) v(lnC) sample("2000-2025") ///
    cmd(poisson P lnC i.d i.year) nbcmd(nbreg P lnC i.d i.year)
r3diag, h(`RG') m(A2) y(P) v(lnM R) sample("2000-2025") ///
    cmd(poisson P lnM R i.d i.year) nbcmd(nbreg P lnM R i.d i.year)
r3diag, h(`RG') m(B2) y(C) v(lnP) sample("2000-2025") ///
    cmd(poisson C lnP i.d i.year) nbcmd(nbreg C lnP i.d i.year)

*--- R2 : sans un département à la fois (erreurs-types robustes) -------------*
quietly levelsof d, local(ds)
foreach j of local ds {
    local lab : label (d) `j'
    quietly poisson P lnC i.d i.year if d != `j', vce(robust)
    post_model, h(`RG') block(R2) m(A1_`j') v(lnC) inf("robust") sample("without `lab'")
    quietly poisson P lnM R i.d i.year if d != `j', vce(robust)
    post_model, h(`RG') block(R2) m(A2_`j') v(lnM R) inf("robust") sample("without `lab'")
    quietly poisson C lnP i.d i.year if d != `j', vce(robust)
    post_model, h(`RG') block(R2) m(B2_`j') v(lnP) inf("robust") sample("without `lab'")
}

*--- Tableaux comparatifs (erreurs-types robustes) ---------------------------*
estimates table A1 A2 B2, keep(lnC lnM R lnP) b(%9.4f) se(%9.4f) p(%9.3f) ///
    stats(N ll) title("Annual: A1 (= B1, media → parliament), A2, B2 (parliament → media)")
estimates table A1 A1x A2 A2x B2 B2x, keep(lnC lnM R lnP) b(%9.4f) se(%9.4f) ///
    p(%9.3f) stats(N ll) title("R1: full sample vs. excluding 2020-2021")
estimates table A1 A1nb A2 A2nb B2 B2nb, keep(lnC lnM R lnP) b(%9.4f) ///
    se(%9.4f) p(%9.3f) stats(N ll) title("R3: Poisson vs. negative binomial (NB2)")

*--- R1 : observations département-année les plus influentes ----------------*
tempname IF
tempfile infl
postfile `IF' str4 model str6 var int(obs year) str40 subcat ///
    double(b_full b_loo dfb) using `infl'
influence, h(`IF') m(A1) v(lnC)   cmd(poisson P lnC i.d i.year)
influence, h(`IF') m(A2) v(lnM R) cmd(poisson P lnM R i.d i.year)
influence, h(`IF') m(B2) v(lnP)   cmd(poisson C lnP i.d i.year)
postclose `IF'
log off reg

*------------------------------------------------------------------------------*
* Analyses par session (S1, S3–S6)
*   Effets fixes département et session ; P, C et M en comptages originaux.
*   Ordre temporel : fenêtre presse avant s → session s → fenêtre presse
*   après s (= avant s+1).
*   - S1, S4, S5 : presse avant s → interventions pendant s (ordre temporel
*     presse → parlement, dans l'intervalle immédiatement précédent).
*   - S3, S6 : interventions pendant s → presse après s (sens inverse).
*   Les annuels A1/A2/B2 restent des associations contemporaines.
*   S1a/S1b : volume vs intensité quotidienne avant la session. Avec des
*   effets fixes de session, la durée de la fenêtre (commune aux 7
*   départements) est absorbée ; S1c/S1d remplacent donc les effets de
*   session par année + saison et contrôlent la durée de la fenêtre.
*------------------------------------------------------------------------------*
use "$SPANEL", clear
xtset d sid
log on reg

est3, h(`RG') block(Session) m(S1a) v(lnCpre) sample("104 sessions") ///
    cmd(poisson P lnCpre i.d i.sid)
est3, h(`RG') block(Session) m(S1b) v(lnD) sample("104 sessions") ///
    cmd(poisson P lnD i.d i.sid)
est3, h(`RG') block(Session) m(S1c) v(lnCpre lnNpre) sample("104 sessions, FE year+season") ///
    cmd(poisson P lnCpre lnNpre i.d i.year i.season_num)
est3, h(`RG') block(Session) m(S1d) v(lnD) sample("104 sessions, FE year+season") ///
    cmd(poisson P lnD i.d i.year i.season_num)

* S3 : interventions en s → critique après s (fenêtre jusqu'à s+1)
est3, h(`RG') block(Session) m(S3a) v(lnP) sample("103 sessions") ///
    cmd(poisson Cpost lnP i.d i.sid)
est3, h(`RG') block(Session) m(S3b) v(lnP lnCpre) sample("103 sessions") ///
    cmd(poisson Cpost lnP lnCpre i.d i.sid)

* S4 : attention médiatique vs part de critique avant la session
est3, h(`RG') block(Session) m(S4) v(lnMpre Rpre) sample("104 sessions") ///
    cmd(poisson P lnMpre Rpre i.d i.sid)

* S5 : hétérogénéité entre départements (une pente par département)
*   ibn.d#c.X donne directement les 7 pentes ; test de Wald d'égalité des
*   7 pentes (chi2, 6 ddl). Inférence : (1) robuste (référence) ;
*   (2) cluster département × législature (49 clusters), qui tient compte de
*   la dépendance temporelle à l'intérieur d'un département. Un cluster par
*   département n'est pas utilisable ici : chaque pente propre à un
*   département n'est identifiée que par un seul cluster.
quietly levelsof d, local(ds)
local s5a ""
local s5m ""
local s5r ""
foreach j of local ds {
    local s5a `s5a' `j'.d#c.lnCpre
    local s5m `s5m' `j'.d#c.lnMpre
    local s5r `s5r' `j'.d#c.Rpre
}
local tA : subinstr local s5a " " " = ", all
local tM : subinstr local s5m " " " = ", all
local tR : subinstr local s5r " " " = ", all
foreach inf in robust dl {
    if "`inf'" == "robust" {
        local vce "vce(robust)"
        local il  "robust"
    }
    else {
        local vce "vce(cluster dl)"
        local il  "cluster(dept x legislature)"
    }
    display as text _n "{hline 78}" _n "Session – S5a (`il')"
    poisson P ibn.d#c.lnCpre i.d i.sid, `vce'
    estimates store S5a_`inf'
    post_model, h(`RG') block(Session) m(S5a) v(`s5a') inf("`il'") sample("104 sessions")
    test `tA'
    post `RG' ("Session") ("S5a") ("Wald: equal lnCpre") (r(chi2)) (.) (.) (.) ///
        (r(p)) (e(N)) ("`il', chi2(`r(df)')") ("H0: 7 slopes equal")

    display as text _n "{hline 78}" _n "Session – S5b (`il')"
    poisson P ibn.d#c.lnMpre ibn.d#c.Rpre i.d i.sid, `vce'
    estimates store S5b_`inf'
    post_model, h(`RG') block(Session) m(S5b) v(`s5m' `s5r') inf("`il'") sample("104 sessions")
    test `tM'
    post `RG' ("Session") ("S5b") ("Wald: equal lnMpre") (r(chi2)) (.) (.) (.) ///
        (r(p)) (e(N)) ("`il', chi2(`r(df)')") ("H0: 7 slopes equal")
    test `tR'
    post `RG' ("Session") ("S5b") ("Wald: equal Rpre") (r(chi2)) (.) (.) (.) ///
        (r(p)) (e(N)) ("`il', chi2(`r(df)')") ("H0: 7 slopes equal")
}

* S6 : interventions pendant s → attention médiatique après s (sens inverse)
est3, h(`RG') block(Session) m(S6a) v(lnP) sample("103 sessions") ///
    cmd(poisson Mpost lnP i.d i.sid)
est3, h(`RG') block(Session) m(S6b) v(lnP lnMpre) sample("103 sessions") ///
    cmd(poisson Mpost lnP lnMpre i.d i.sid)
* S6c/S6d (optionnels) : ton après s = Poisson des critiques avec
*   exposition = mentions après s, c.-à-d. un modèle de la part Cpost/Mpost
est3, h(`RG') block(Session) m(S6c) v(lnP) sample("103 sessions, exposure Mpost") ///
    cmd(poisson Cpost lnP i.d i.sid if Mpost > 0) opts(exposure(Mpost))
est3, h(`RG') block(Session) m(S6d) v(lnP Rpre) sample("103 sessions, exposure Mpost") ///
    cmd(poisson Cpost lnP Rpre i.d i.sid if Mpost > 0) opts(exposure(Mpost))

estimates table S1a S1b S1c S1d, keep(lnCpre lnD lnNpre) b(%9.4f) se(%9.4f) ///
    p(%9.3f) stats(N ll) title("S1: pre-session criticism → interventions in session s")
estimates table S1a S3a S3b, keep(lnCpre lnP) b(%9.4f) se(%9.4f) p(%9.3f) ///
    stats(N ll) title("Forward (S1) vs reverse (S3: parliament → post-session criticism)")
estimates table S1a S4, keep(lnCpre lnMpre Rpre) b(%9.4f) se(%9.4f) p(%9.3f) ///
    stats(N ll) title("S4: media attention vs criticism share, pre-session")
capture noisily estimates table S5a_robust S5a_dl, b(%9.4f) se(%9.4f) p(%9.3f) ///
    stats(N ll) keep(`s5a') title("S5a: department-specific slopes of ln(1+C_pre)")
capture noisily estimates table S5b_robust S5b_dl, b(%9.4f) se(%9.4f) p(%9.3f) ///
    stats(N ll) keep(`s5m' `s5r') ///
    title("S5b: department-specific slopes of ln(1+M_pre) and R_pre")
estimates table S3a S3b S6a S6b S6c S6d, keep(lnP lnCpre lnMpre Rpre) b(%9.4f) ///
    se(%9.4f) p(%9.3f) stats(N ll) ///
    title("Reverse direction: interventions in s → criticism (S3), attention (S6a/b), tone (S6c/d) after s")

log close reg
postclose `RG'

use "$TAB/regressions_all.dta", clear
export delimited using "$TAB/regressions_all.csv", replace

use `infl', clear
gen double absdfb = abs(dfb)
gen double pct = 100 * dfb / b_full
gsort model var -absdfb
by model var: gen rank = _n
export delimited model var rank year subcat b_full b_loo dfb pct ///
    using "$TAB/R1_influential_observations.csv", replace
display as text _n "R1 – 10 observations les plus influentes par coefficient :"
list model var year subcat b_full b_loo pct if rank <= 10, noobs sepby(model var)
restore

*------------------------------------------------------------------------------*
* Figure R2 – Coefficients sans un département à la fois
*------------------------------------------------------------------------------*
preserve
use "$TAB/regressions_all.dta", clear
keep if inference == "robust" & ///
    (inlist(block, "Annual", "Bidirectional") | block == "R2")
gen base = substr(model, 1, 2)
keep if inlist(base, "A1", "A2", "B2")
gen byte full = block != "R2"
gen j = cond(full, 0, real(substr(model, 4, .)))
gen y = 8 - j
local ylab `"8 "Full sample""'
forvalues j = 1/7 {
    quietly levelsof sample if j == `j', local(sj) clean
    local ylab `"`ylab' `=8-`j'' "`sj'""'
}
local n 0
foreach c in "A1 lnC" "A2 lnM" "A2 R" "B2 lnP" {
    local ++n
    tokenize `c'
    if "`1' `2'" == "A1 lnC" local tt "A1: ln(1+C) → P"
    if "`1' `2'" == "A2 lnM" local tt "A2: ln(1+M) → P"
    if "`1' `2'" == "A2 R"   local tt "A2: share critical R → P"
    if "`1' `2'" == "B2 lnP" local tt "B2: ln(1+P) → C"
    quietly summarize b if base == "`1'" & var == "`2'" & full, meanonly
    local bf = r(mean)
    twoway (rcap lo hi y if base == "`1'" & var == "`2'", horizontal lcolor(gs6)) ///
           (scatter y b if base == "`1'" & var == "`2'" & !full,               ///
                mcolor("`colParl'") msymbol(O))                                 ///
           (scatter y b if base == "`1'" & var == "`2'" & full,                ///
                mcolor("`colMedia'") msymbol(D)),                               ///
        xline(`bf', lpattern(dash) lcolor("`colMedia'")) xline(0, lcolor(gs10)) ///
        ylabel(`ylab', angle(0) labsize(vsmall) nogrid noticks)                ///
        legend(off) ytitle("") xtitle("β (95% CI, robust SE)", size(small))    ///
        title("`tt'", size(small)) name(r2g`n', replace) nodraw
}
graph combine r2g1 r2g2 r2g3 r2g4, cols(2) imargin(small)                   ///
    title("Robustness R2 – Leave-one-department-out", size(medium))
graph export "$GR/figR2_leave_one_department_out.png", replace width(2400)
restore

*------------------------------------------------------------------------------*
* Figure 9 – Critique avant session et interventions, par session
*   indices : moyenne des 4 sessions de 2000 = 100, par département
*   presse : critiques par jour dans la fenêtre pré-session (D)
*------------------------------------------------------------------------------*
preserve
use "$SPANEL", clear
bysort d: egen double Dref = mean(cond(year == 2000, D, .))
bysort d: egen double Pref = mean(cond(year == 2000, P, .))
assert Dref > 0 & Pref > 0 & !missing(Dref, Pref)
gen double ID = D / Dref * 100
gen double IP = P / Pref * 100
export delimited sid session_name subcat D P Dref Pref ID IP ///
    using "$TAB/fig9_sessions_media_vs_parliament.csv", replace

twoway (line ID xs, lwidth(medthin) lcolor("`colMedia'"))                  ///
       (line IP xs, lwidth(medthin) lcolor("`colParl'")),                  ///
    by(subcat, cols(4) note("") legend(at(8) pos(0))                       ///
       title("Figure 9 – Pre-session media criticism vs. interventions by session", size(medium))) ///
    yline(100, lpattern(dash) lcolor(gs8))                                 ///
    legend(order(1 "Media criticism per day before the session"            ///
                 2 "Interventions during the session") cols(1) size(small)) ///
    xlabel(2000(10)2020) ylabel(, angle(0))                                ///
    xtitle("Parliamentary session") ytitle("Index (sessions of 2000 = 100)") ///
    subtitle(, size(small))
graph export "$GR/fig9_sessions_media_vs_parliament.png", replace width(2400)
restore

*------------------------------------------------------------------------------*
* Figure 10 – Corrélations par session (exploratoires)
*   Colonne 1 : corr( ln(1+C_pre,s), ln(1+P_s) ) – même session
*   Colonne 2 : même corrélation sur les résidus d'une régression sur effets
*   fixes département + session (tendances communes et saisons ôtées)
*------------------------------------------------------------------------------*
preserve
use "$SPANEL", clear
xtset d sid
quietly regress lnCpre i.d i.sid
predict double rC, residuals
quietly regress lnP i.d i.sid
predict double rP, residuals

quietly levelsof d, local(ds)
local nd : word count `ds'
tempname H
tempfile c10
postfile `H' str40 subcat byte(d col) double r int N using `c10'
local ylab ""
foreach j of local ds {
    local lab : label (d) `j'
    local yy = `nd' + 1 - `j'
    local ylab `"`ylab' `yy' "`lab'""'
    local c 0
    foreach pair in "lnCpre lnP" "rC rP" {
        quietly correlate `pair' if d == `j'
        post `H' ("`lab'") (`j') (`c') (r(rho)) (r(N))
        local ++c
    }
}
postclose `H'
use `c10', clear
export delimited using "$TAB/fig10_session_correlations.csv", replace
forvalues c = 0/1 {
    quietly summarize N if col == `c', meanonly
    local N`c' = r(max)
}

gen y  = `nd' + 1 - d
gen lo = col - 0.48
gen hi = col + 0.48
gen byte bin = min(8, max(1, floor((r + 1) / 0.25) + 1))
gen str6 lbl = string(r, "%4.2f")

local h1 "33 102 172"
local h2 "67 147 195"
local h3 "146 197 222"
local h4 "209 229 240"
local h5 "253 219 199"
local h6 "244 165 130"
local h7 "214 96 77"
local h8 "178 24 43"
local hl1 "−1.00 to −0.75"
local hl2 "−0.75 to −0.50"
local hl3 "−0.50 to −0.25"
local hl4 "−0.25 to 0.00"
local hl5 "0.00 to 0.25"
local hl6 "0.25 to 0.50"
local hl7 "0.50 to 0.75"
local hl8 "0.75 to 1.00"
local plots ""
local leg   ""
local n     0
forvalues b = 8(-1)1 {
    quietly count if bin == `b'
    if r(N) > 0 {
        local ++n
        local plots `"`plots' (rbar lo hi y if bin == `b', horizontal barwidth(0.95) fcolor("`h`b''") lwidth(none))"'
        local leg   `"`leg' `n' "`hl`b''""'
    }
}
twoway `plots'                                                             ///
       (scatter y col, msymbol(none) mlabel(lbl) mlabpos(0)                ///
                mlabcolor(black) mlabsize(small)),                         ///
    ylabel(`ylab', angle(0) noticks nogrid labsize(small))                 ///
    xlabel(0 `""Same session" "(logs)" "N = `N0'""'                         ///
           1 `""Same session, net of" "dept + session effects" "N = `N1'""', ///
           noticks nogrid labsize(small))                                  ///
    xscale(range(-0.5 1.5)) yscale(range(0.5 `=`nd' + 0.5'))              ///
    legend(order(`leg') cols(1) pos(3) size(small)                         ///
           title("Pearson r", size(small)))                                ///
    xtitle("") ytitle("")                                                  ///
    title("Figure 10 – Session-level media–parliament correlations", size(medium)) ///
    subtitle("ln(1+pre-session criticism) vs ln(1+interventions in the same session); exploratory", size(small))
graph export "$GR/fig10_session_correlations_heatmap.png", replace width(2400)
restore

*------------------------------------------------------------------------------*
* Figure 11 – S5 : pentes propres à chaque département (IC à 95 %)
*   IC : cluster département × législature (49 clusters) ; ligne pointillée :
*   pente commune (S1a pour ln(1+C_pre), S4 pour ln(1+M_pre) et R_pre) ;
*   sous-titre : p du test de Wald d'égalité des 7 pentes (même inférence)
*------------------------------------------------------------------------------*
preserve
use "$SPANEL", clear
quietly levelsof d, local(ds)
local ylab ""
foreach j of local ds {
    local lab : label (d) `j'
    local ylab `"`ylab' `=8-`j'' "`lab'""'
}
use "$TAB/regressions_all.dta", clear
foreach t in "S1a lnCpre" "S4 lnMpre" "S4 Rpre" {
    tokenize `t'
    quietly summarize b if model == "`1'" & var == "`2'" & inference == "robust", meanonly
    local pool_`2' = r(mean)
}
foreach w in lnCpre lnMpre Rpre {
    quietly summarize p if var == "Wald: equal `w'" & strpos(inference, "legislature"), meanonly
    local wald_`w' : display %5.3f r(mean)
}
keep if inlist(model, "S5a", "S5b") & strpos(var, "#c.") & ///
    inference == "cluster(dept x legislature)"
gen d = real(substr(var, 1, strpos(var, ".") - 1))
gen str8 x = substr(var, strpos(var, "#c.") + 3, .)
gen y = 8 - d
export delimited model x d b lo hi p N using "$TAB/fig11_S5_department_slopes.csv", replace

local n 0
foreach w in lnCpre lnMpre Rpre {
    local ++n
    if "`w'" == "lnCpre" local tt "S5a: ln(1+C_pre) → P"
    if "`w'" == "lnMpre" local tt "S5b: ln(1+M_pre) → P"
    if "`w'" == "Rpre"   local tt "S5b: criticism share R_pre → P"
    local pts ""
    foreach j of local ds {
        local pts `"`pts' (scatter y b if x == "`w'" & d == `j', mcolor("`col`j''") msymbol(O) msize(medlarge))"'
    }
    twoway (rcap lo hi y if x == "`w'", horizontal lcolor(gs7)) `pts',      ///
        xline(`pool_`w'', lpattern(dash) lcolor(black)) xline(0, lcolor(gs11)) ///
        ylabel(`ylab', angle(0) labsize(small) nogrid noticks)              ///
        yscale(range(0.5 7.5)) legend(off) ytitle("")                       ///
        xtitle("β (95% CI)", size(small))                                   ///
        title("`tt'", size(medsmall))                                       ///
        subtitle("Wald test, equal slopes: p = `wald_`w''", size(small))    ///
        name(f11g`n', replace) nodraw
}
graph combine f11g1 f11g2 f11g3, cols(3) imargin(small) xsize(12) ysize(5) ///
    title("Figure 11 – Department-specific pre-session media–parliament slopes (S5)", size(medium)) ///
    note("95% CI clustered by department × legislature (49 clusters). Dashed line: common slope (S1a, S4).", size(vsmall))
graph export "$GR/fig11_S5_department_slopes.png", replace width(2400)
restore

*------------------------------------------------------------------------------*
* Fin – graphiques dans $GR ; données des figures, panels et régressions
* dans $TAB (regressions_all.csv, regressions_media_parliament.log,
* R1_influential_observations.csv)
*------------------------------------------------------------------------------*
