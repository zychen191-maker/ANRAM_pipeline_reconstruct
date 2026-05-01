



# ANRAM v2 Python pipeline

This script reconstructs the core ANRAM workflow in Python for a segment-level iRAP dataset that already contains:

- coded iRAP attributes
- precomputed vehicle SRS (Star-rating Scores) component columns
- segment-level observed crash counts for the five ANRAM crash types


## Conceptual overview: how ANRAM combines exposure, risk and data

This pipeline reconstructs the ANRAM workflow as a structured combination of three different concepts:

- **Exposure-driven crash expectation**, using Safety Performance Functions (SPF)
- **Infrastructure-driven risk profile**, using iRAP Star Rating Scores (SRS)
- **Observed crash history**, using an Empirical Bayes adjustment

The purpose of this section is to connect these concepts mathematically and intuitively, especially for our team members who are already familiar with AusRAP star ratings.

### Safety Performance Functions: modelling exposure

The Safety Performance Function (SPF) forms the core of the Crash Prediction Model (CPM). It estimates the expected number of crashes, or FSI crashes, on a road section based on exposure (not Infrastructure!):

$$
N = C \cdot L \cdot \mathrm{AADT}^{\,b}
$$

Where:

- $N$ = expected crashes, or expected FSI
- $L$ = section length
- $\mathrm{AADT}$ = traffic volume
- $C, b$ = model constants derived from historical crash data

The SPF answers:

> Given how much traffic uses this road and how long it is, how many crashes should we expect on average?

Importantly, the SPF does not use iRAP attributes or star ratings directly. It reflects baseline crash frequency driven by exposure. Within ANRAM, the SPF contributes the expected crash count $N$, which is later adjusted by crash type using SRS-based weighting factors.

### From crash counts to Empirical Bayes

Crash counts are commonly modelled as Poisson-distributed conditional on a true underlying rate $\lambda$, with $\lambda$ varying across sites:

$$
Y \mid \lambda \sim \mathrm{Poisson}(\lambda)
$$

A Poisson-Gamma framework is often used to represent this site-to-site variation:

$$
\lambda \sim \mathrm{Gamma}(\alpha, \beta)
$$

This leads to a Negative Binomial distribution for crash counts and a closed-form posterior expectation for the true crash rate. In ANRAM, this logic appears as the Empirical Bayes form:

$$
E = w \cdot O + (1 - w) \cdot N
$$

Where:

$$
w = \frac{1}{1 + kN}
$$

And:

- $E$ = final expected FSI after Empirical Bayes adjustment
- $O$ = observed crashes or observed FSI
- $N$ = model-predicted crashes or predicted FSI
- $k$ = overdispersion parameter

This equation blends observed crashes with predicted crashes based on how reliable the observed data is. Low crash counts rely more heavily on the model; stronger observed crash history has more influence on the final estimate. This is the Crash Validation Module (CVM) in ANRAM.

### Where Star Rating Score fits

For teams familiar with AusRAP, the key question is:

> If SPF gives expected crashes, where does SRS come in?

SRS is not used inside the SPF and does not directly set the total exposure-based crash volume. Instead, SRS enters through the Risk Assessment Module (RAM) as a weighting factor:

$$
w_i = \frac{\mathrm{SRS}_i}{\text{Average SRS for the road stereotype}}
$$

The weighting factor is then used in the crash-type prediction:

$$
N_i = w_i \cdot N
$$

Intuitively:

- SPF determines how many crashes are expected.
- SRS helps determine what kind of crashes are expected.

In short:

> SPF sets the scale; SRS sets the shape.

### Connecting ANRAM to AusRAP intuition

From an AusRAP perspective, SRS already encodes how road attributes influence risk for crash types such as:

- run-off-road crashes
- head-on crashes
- intersection crashes

ANRAM leverages this by:

1. Taking SPF exposure-based crashes $N$
2. Using SRS to create crash-type predictions $N_i$
3. Applying Empirical Bayes to reconcile predictions with observed crashes

The conceptual pipeline is:

```text
SPF exposure model -> total predicted crashes (N)
                         |
                         v
iRAP SRS profile -> crash-type predicted crashes (N_i)
                         |
                         v
Observed crashes -> Empirical Bayes adjustment (E_i)
                         |
                         v
Final ANRAM FSI
```

### Key takeaways

- SPF provides a statistically calibrated expectation of crash frequency.
- SRS translates infrastructure design into crash-type risk profiles.
- Empirical Bayes stabilises noisy crash data by combining model predictions with observed history.

Together, ANRAM can be interpreted as a hybrid model that combines engineering-based risk from iRAP with statistical crash modelling from SPF and Empirical Bayes methods.

This separation matters because ANRAM deliberately separates:

- exposure modelling through SPF
- risk profiling through SRS
- data correction through Empirical Bayes

That makes the framework transparent, modular and transferable across networks, while still grounding it in both road design principles and observed crash behaviour.





## What this v2 pipeline does

It implements the classical ANRAM flow:

1. **RAM (Risk Assessment Module)**
$$

w_i = \frac{\mathrm{SRS}_i}{{\text{Average SRS for the road type}}}

$$
   - uses the iRAP-derived SRS (star-rating scores) component columns already present in the dataset
   - builds section-level crash-type SRS values
   - computes ANRAM weighting factors as section SRS / stereotype-average SRS

2. **CPM (Crash Prediction Model)**

   - Core SPF (Safety Performance Function)
$$
N = C \cdot L \cdot \mathrm{AADT}^{\,b}
$$

   - Crash-type disaggregation
$$
N_i = w_i \cdot N
$$

   - uses the Appendix C Safety Performance Functions from the ANRAM report
   - applies the Table 4.2 calibration factors
   - computes crash-type Predicted FSI and total Predicted FSI

3. **CVM (Crash Validation Module)**


$$
E_i = w \cdot O_i + (1 - w) \cdot N_i
$$
   - combines Predicted FSI and Observed FSI using the ANRAM Empirical Bayes equation
   - uses the constant overdispersion value `k = 0.45`

4. **Outputs**
   - enriched segment-level data
   - section-level ANRAM outputs
   - priority ranking of sections
   - stereotype summary table

## Important modelling notes

This reconstruction is intentionally aligned to the report, but there are still a few practical choices:

- **Road stereotype**
  - if the input already has a road stereotype column, pass it in via `--config-json`
  - otherwise the script infers the six ANRAM stereotypes from `Area type`, `Carriageway`, and `Vehicle flow (AADT)` using the report's indicative ranges

- **Run-off-road SRS**
  - built as `Vehicle SRS Run-Off LOC Driver-Side + Vehicle SRS Run-Off LOC Passenger-Side`

- **Head-on SRS**
  - built as `Vehicle SRS Head-On LOC + Vehicle SRS Head-On Overtaking`

- **Intersection SRS**
  - uses `Vehicle SRS Intersection`

- **Other SRS**
  - ANRAM defines Other SRS as the average of Head-on SRS and Intersection SRS

- **Pedestrian SRS**
  - the script uses a neutral pedestrian SRS of 1.0 while still carrying observed pedestrian crash counts through CPM/CVM

## Required columns

The default column mapping matches the field names you supplied, including:

- `Smoothed Section ID`
- `Road name`
- `Section`
- `Length`
- `Vehicle flow (AADT)`
- `Area type`
- `Carriageway`
- `Vehicle SRS Run-Off LOC Driver-Side`
- `Vehicle SRS Run-Off LOC Passenger-Side`
- `Vehicle SRS Head-On LOC`
- `Vehicle SRS Head-On Overtaking`
- `Vehicle SRS Intersection`
- `Vehicle SRS Property Access`
- `Vehicle SRS Total Smoothed`
- `Vehicle Star Rating Smoothed`
- the observed crash count columns (can be obtained from crash history, with crash types mapped by the DCA code from each jurisdiction):
  - `Run-off-road`
  - `Head-on`
  - `Intersection`
  - `Pedestrian`
  - `Other`

## Usage

### Excel input to Excel output

```bash
python anram_v2_pipeline.py input.xlsx output.xlsx --sheet-name Sheet1
```

### CSV input to Excel output

```bash
python anram_v2_pipeline.py input.csv output.xlsx
```

### Custom config example

Create a small JSON file such as:

```json
{
  "road_stereotype_col": "Road stereotype"
}
```

Then run:

```bash
python anram_v2_pipeline.py input.xlsx output.xlsx --config-json config.json
```

## Main output sheets

- `segments_enriched`
- `sections`
- `priority_ranking`
- `stereotype_summary`

## Best next refinement

The strongest future refinement would be to pass in an explicit ANRAM road stereotype column rather than relying on inference.

## Output sheet heading guide

### `segments_enriched`

This sheet keeps every original input iRAP and mapped-crash column, then adds the ANRAM working fields used by the section aggregation.

| Heading | Represents |
| --- | --- |
| Original iRAP coding columns, e.g. `Road name`, `Section`, `Distance`, `Length`, `Latitude`, `Longitude`, `Carriageway`, `Area type`, `Speed limit`, `Vehicle flow (AADT)`, `Smoothed Section ID`, star-rating and SRS columns | The source segment-level iRAP attributes from the input file. These are retained unchanged except for numeric coercion inside the pipeline calculations. |
| Original mapped crash columns: `Head-on`, `Intersection`, `Other`, `Pedestrian`, `Run-off-road` | Segment-level observed crash counts assigned during the crash-to-iRAP mapping step. |
| `srs_runoff` | Crash-type SRS proxy for run-off-road crashes: driver-side run-off-road SRS plus passenger-side run-off-road SRS. |
| `srs_headon` | Crash-type SRS proxy for head-on crashes: head-on loss-of-control SRS plus head-on overtaking SRS. |
| `srs_intersection` | Crash-type SRS proxy for intersection crashes, copied from `Vehicle SRS Intersection`. |
| `srs_other` | Crash-type SRS proxy for other crashes, calculated as the average of `srs_headon` and `srs_intersection`. |
| `srs_pedestrian` | Neutral pedestrian SRS value used by this reconstruction because ANRAM v1.0 did not calibrate pedestrian SRS. |
| `observed_runoff` | Clean numeric run-off-road observed crash count used by the model. |
| `observed_headon` | Clean numeric head-on observed crash count used by the model. |
| `observed_intersection` | Clean numeric intersection observed crash count used by the model. |
| `observed_pedestrian` | Clean numeric pedestrian observed crash count used by the model. |
| `observed_other` | Clean numeric other observed crash count used by the model. |
| `road_stereotype` | ANRAM road stereotype for the segment. It is either copied from a configured input column or inferred from area type, carriageway, and AADT. |

### `sections`

This sheet aggregates the segment data to `Smoothed Section ID` and contains the main ANRAM calculation outputs.

| Heading | Represents |
| --- | --- |
| `section_id` | Section identifier, derived from `Smoothed Section ID`. |
| `road_name` | First non-empty road name within the section. |
| `section` | First non-empty source section label within the section group. |
| `road_stereotype` | Most common ANRAM road stereotype among the section's segments. |
| `segment_count` | Number of input iRAP segments aggregated into the section. |
| `length_km` | Total section length in kilometres, summed from segment `Length`. |
| `mean_aadt` | Mean vehicle flow AADT across the section. |
| `srs_runoff` | Mean section run-off-road SRS proxy. |
| `srs_headon` | Mean section head-on SRS proxy. |
| `srs_intersection` | Mean section intersection SRS proxy. |
| `srs_pedestrian` | Mean section pedestrian SRS proxy. |
| `srs_other` | Mean section other-crash SRS proxy. |
| `srs_total_smoothed` | Mean smoothed total vehicle SRS for the section. |
| `star_rating_smoothed` | Mean smoothed vehicle star rating for the section. |
| `property_access_srs` | Mean vehicle property-access SRS for the section. |
| `observed_runoff` | Total observed run-off-road crashes in the section. |
| `observed_headon` | Total observed head-on crashes in the section. |
| `observed_intersection` | Total observed intersection crashes in the section. |
| `observed_pedestrian` | Total observed pedestrian crashes in the section. |
| `observed_other` | Total observed other crashes in the section. |
| `observed_total` | Total observed crashes across the five ANRAM crash types. |
| `avg_srs_runoff_stereotype` | Average `srs_runoff` for all sections with the same road stereotype. |
| `wf_runoffroad` | Run-off-road weighting factor: section `srs_runoff` divided by stereotype average `srs_runoff`. |
| `avg_srs_headon_stereotype` | Average `srs_headon` for all sections with the same road stereotype. |
| `wf_headon` | Head-on weighting factor: section `srs_headon` divided by stereotype average `srs_headon`. |
| `avg_srs_intersection_stereotype` | Average `srs_intersection` for all sections with the same road stereotype. |
| `wf_intersection` | Intersection weighting factor: section `srs_intersection` divided by stereotype average `srs_intersection`. |
| `avg_srs_pedestrian_stereotype` | Average `srs_pedestrian` for all sections with the same road stereotype. |
| `wf_pedestrian` | Pedestrian weighting factor: section `srs_pedestrian` divided by stereotype average `srs_pedestrian`. |
| `avg_srs_other_stereotype` | Average `srs_other` for all sections with the same road stereotype. |
| `wf_other` | Other-crash weighting factor: section `srs_other` divided by stereotype average `srs_other`. |
| `mean_fsi_runoffroad` | Baseline run-off-road FSI estimate from the ANRAM safety performance function before weighting and calibration. |
| `predicted_fsi_runoffroad` | Calibrated and SRS-weighted predicted run-off-road FSI. |
| `eb_weight_runoffroad` | Empirical Bayes weight applied to predicted versus observed run-off-road FSI. |
| `anram_fsi_runoffroad` | Final ANRAM run-off-road FSI after Empirical Bayes blending. |
| `mean_fsi_headon` | Baseline head-on FSI estimate from the safety performance function. |
| `predicted_fsi_headon` | Calibrated and SRS-weighted predicted head-on FSI. |
| `eb_weight_headon` | Empirical Bayes weight applied to predicted versus observed head-on FSI. |
| `anram_fsi_headon` | Final ANRAM head-on FSI after Empirical Bayes blending. |
| `mean_fsi_intersection` | Baseline intersection FSI estimate from the safety performance function. |
| `predicted_fsi_intersection` | Calibrated and SRS-weighted predicted intersection FSI. |
| `eb_weight_intersection` | Empirical Bayes weight applied to predicted versus observed intersection FSI. |
| `anram_fsi_intersection` | Final ANRAM intersection FSI after Empirical Bayes blending. |
| `mean_fsi_pedestrian` | Baseline pedestrian FSI estimate from the safety performance function. |
| `predicted_fsi_pedestrian` | Calibrated and SRS-weighted predicted pedestrian FSI. |
| `eb_weight_pedestrian` | Empirical Bayes weight applied to predicted versus observed pedestrian FSI. |
| `anram_fsi_pedestrian` | Final ANRAM pedestrian FSI after Empirical Bayes blending. |
| `mean_fsi_other` | Baseline other-crash FSI estimate from the safety performance function. |
| `predicted_fsi_other` | Calibrated and SRS-weighted predicted other-crash FSI. |
| `eb_weight_other` | Empirical Bayes weight applied to predicted versus observed other-crash FSI. |
| `anram_fsi_other` | Final ANRAM other-crash FSI after Empirical Bayes blending. |
| `predicted_fsi_total` | Sum of all five predicted FSI columns. |
| `anram_fsi_total` | Sum of all five final ANRAM FSI columns. |
| `predicted_fsi_per_km` | Predicted FSI total divided by section length. |
| `anram_fsi_per_km` | Final ANRAM FSI total divided by section length. |
| `srs_total_band` | Indicative risk band based on smoothed total SRS. |
| `anram_fsi_band` | Dataset-relative quintile band based on final ANRAM FSI per kilometre. |

### `priority_ranking`

This sheet has the same headings as `sections`, but rows are sorted from highest to lowest priority using `anram_fsi_total` and then `anram_fsi_per_km`.

### `stereotype_summary`

| Heading | Represents |
| --- | --- |
| `road_stereotype` | ANRAM road stereotype group. |
| `sections` | Number of unique sections in the stereotype group. |
| `total_length_km` | Total length of all sections in the stereotype group. |
| `total_observed_fsi` | Sum of observed crash counts across all sections in the stereotype group. |
| `total_predicted_fsi` | Sum of predicted FSI across all sections in the stereotype group. |
| `total_anram_fsi` | Sum of final ANRAM FSI across all sections in the stereotype group. |
| `avg_srs_total` | Average smoothed total vehicle SRS across sections in the stereotype group. |
