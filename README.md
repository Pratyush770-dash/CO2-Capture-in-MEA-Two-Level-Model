CO2-Capture-in-MEA-Two-Level-Model
==================================

This repository contains the programs and results of my project on the absorption of CO₂ in aqueous monoethanolamine (MEA). The work is shown on the poster CHEMCON26-TPP-0159 of CHEMCON 2026, Mumbai, and is described at greater length in the report.

Packed absorbers are generally designed from the product K<sub>G</sub>a, in which the reaction is taken care of by an enhancement factor E. Very often E is simply taken equal to the Hatta number, i.e. the pseudo-first-order (PFO) limit, and the MEA at the interface is then supposed to remain at its bulk value. The object of the work was to find what error is made in the packed height in this way.

Repository structure
--------------------

    CO2-Capture-in-MEA-Two-Level-Model/
    ├── README.md
    ├── absorber.py                      film results, theory and the packed column
    ├── film_study.py                    mesh check, loading, contours, lean loading and L/G
    ├── requirements.txt
    ├── fluent/
    │   ├── fluent_outlet_profiles.csv   CO2 and MEA at the outlet, Cases A and B
    │   ├── film_inlet_0p2mm.prof        velocity profile read in at the inlet
    │   └── plots/                       XY plots as saved from Fluent
    ├── results/                         figures, CSV files and results_summary.txt
    ├── report/
    │   └── CO2_MEA_Two_Level_Model_Report.pdf
    └── poster/
        └── CHEMCON2026_poster_FINAL_36x48in.pdf

What was done
-------------

The reacting film of a wetted-wall contactor (150 mm × 0.2 mm) was solved in ANSYS Fluent, once without reaction, once with fresh MEA (Case A) and once with lean MEA of loading 0.20 (Case B). The values of k<sub>L</sub> and E obtained from it were checked against Higbie, PFO and DeCoursey, and the same film was solved again by a finite-volume program in Python. With the value of E so found a packed absorber was calculated by a rate-based model, and the height for 90% capture was determined with and without the consumption of MEA.

Running the programs
--------------------

Both programs are in Python 3, and besides numpy, scipy and matplotlib nothing is needed.

    pip install -r requirements.txt
    python absorber.py
    python film_study.py

The film and the column are dealt with in `absorber.py`, which takes about half a minute. The mesh check, the effect of loading, the contours and the heights at other lean loadings and L/G are found by `film_study.py`, for which one or two minutes should be allowed. The latter takes its data from `absorber.py`, and the two must therefore be left in the same folder. Whatever is calculated goes into the folder `results`, and the numbers are collected in `results_summary.txt`.

At the end of `absorber.py` the results are compared with those of the reference run. If the operating point in Section 1 is altered the comparison is of course no longer made.

The Fluent case files are not kept here. The settings will be found in the report, and the velocity profile for the inlet in the folder `fluent`.

Results
-------

Film, from Fluent and theory:

| | Case A, fresh MEA | Case B, loading 0.20 |
|---|---|---|
| k<sub>L,eff</sub> (m/s) | 8.13×10⁻³ | 5.95×10⁻³ |
| E, Fluent | 231 | 169 |
| E, DeCoursey | 226 | 164 |
| E, PFO | 281 | 218 |

Absorber, 13% CO₂ and lean loading 0.20:

| | Mean K<sub>G</sub>a (10⁻⁴ kmol m⁻³ s⁻¹ kPa⁻¹) | Height for 90% capture (m) | Capture at 3.93 m |
|---|---|---|---|
| No reaction | 0.015 | 424 | 2.0% |
| PFO | 1.60 | 3.93 | 90.0% |
| Consumption of MEA allowed for | 1.52 | 4.15 | 88.6% |

When the consumption of MEA is left out, the column is made 5% too short, 3.93 m instead of 4.15 m. At a lean loading of 0.30 the error is 10%. It is no larger because MEA is low only near the gas inlet.

![Results for the column](results/fig1_column.png)

Limitations
-----------

The film is isothermal, smooth and laminar, the reaction is irreversible and pressure drop is neglected. Against wetted-wall data the liquid-film coefficient of the model is 48% low at a loading of 0.25, 4% low at 0.35 and 19% high at 0.43. The heights are therefore approximate, and it is rather the difference between the two calculations that can be relied upon.

Author
------

**Pratyush Dash**  
B.Tech Chemical Engineering, KIIT University, Bhubaneswar
