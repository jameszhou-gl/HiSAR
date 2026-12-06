"""Conservative unit metadata for Clin-JEPA-style MIMIC-IV features.

MIMIC-Code derived tables usually normalize values and drop raw unit columns.
This registry records the units we are willing to display in text, plus a
status label so downstream code can avoid treating assumptions as verified.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class UnitSpec:
    """Display unit metadata for one derived feature."""

    display_unit: str | None
    status: str
    note: str = ""

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


UNIT_STATUS_DESCRIPTIONS: dict[str, str] = {
    "sql_normalized": "MIMIC-Code SQL performs an explicit unit conversion or normalization.",
    "raw_verified": "Raw MIMIC unit distribution should match the display unit.",
    "assumed_standard": "Common clinical unit inferred from MIMIC-Code concept conventions; review raw units before use in final text.",
    "unitless": "Score, index, ratio, boolean, or stage without a physical unit.",
    "categorical": "Categorical/text value; no unit should be appended.",
    "needs_review": "Unit is unclear or may vary by item/source; inspect SQL and raw units before use.",
}


def unit(display_unit: str, status: str, note: str = "") -> UnitSpec:
    return UnitSpec(display_unit=display_unit, status=status, note=note)


UNITLESS = UnitSpec(None, "unitless")
CATEGORICAL = UnitSpec(None, "categorical")
NEEDS_REVIEW = UnitSpec(None, "needs_review")


CANONICAL_UNITS: dict[tuple[str, str], UnitSpec] = {
    # Measurements: vitalsign
    ("vitalsign", "heart_rate"): unit("bpm", "assumed_standard"),
    ("vitalsign", "sbp"): unit("mmHg", "assumed_standard"),
    ("vitalsign", "dbp"): unit("mmHg", "assumed_standard"),
    ("vitalsign", "mbp"): unit("mmHg", "assumed_standard"),
    ("vitalsign", "sbp_ni"): unit("mmHg", "assumed_standard"),
    ("vitalsign", "dbp_ni"): unit("mmHg", "assumed_standard"),
    ("vitalsign", "mbp_ni"): unit("mmHg", "assumed_standard"),
    ("vitalsign", "resp_rate"): unit("breaths/min", "assumed_standard"),
    ("vitalsign", "temperature"): unit(
        "degC",
        "sql_normalized",
        "MIMIC-Code converts Fahrenheit temperature itemids to Celsius.",
    ),
    ("vitalsign", "spo2"): unit("%", "assumed_standard"),
    ("vitalsign", "glucose"): unit("mg/dL", "assumed_standard"),
    # Measurements: blood gas
    ("bg", "so2"): unit("%", "assumed_standard"),
    ("bg", "po2"): unit("mmHg", "assumed_standard"),
    ("bg", "pco2"): unit("mmHg", "assumed_standard"),
    ("bg", "fio2"): unit(
        "%",
        "sql_normalized",
        "MIMIC-Code converts fraction-style FiO2 values to percent.",
    ),
    ("bg", "fio2_chartevents"): unit(
        "%",
        "sql_normalized",
        "MIMIC-Code converts fraction-style FiO2 chart values to percent.",
    ),
    ("bg", "ph"): UNITLESS,
    ("bg", "baseexcess"): unit("mEq/L", "assumed_standard"),
    ("bg", "bicarbonate"): unit("mEq/L", "assumed_standard"),
    ("bg", "totalco2"): unit("mEq/L", "assumed_standard"),
    ("bg", "hematocrit"): unit("%", "assumed_standard"),
    ("bg", "hemoglobin"): unit("g/dL", "assumed_standard"),
    ("bg", "chloride"): unit("mEq/L", "assumed_standard"),
    ("bg", "calcium"): unit("mmol/L", "raw_verified", "Blood-gas calcium is ionized calcium."),
    ("bg", "potassium"): unit("mEq/L", "assumed_standard"),
    ("bg", "sodium"): unit("mEq/L", "assumed_standard"),
    ("bg", "lactate"): unit("mmol/L", "assumed_standard"),
    ("bg", "glucose"): unit("mg/dL", "assumed_standard"),
    ("bg", "aado2"): unit("mmHg", "assumed_standard"),
    ("bg", "aado2_calc"): unit("mmHg", "assumed_standard"),
    ("bg", "pao2fio2ratio"): UNITLESS,
    # Measurements: labs
    ("chemistry", "albumin"): unit("g/dL", "assumed_standard"),
    ("chemistry", "globulin"): unit("g/dL", "assumed_standard"),
    ("chemistry", "total_protein"): unit("g/dL", "assumed_standard"),
    ("chemistry", "aniongap"): unit("mEq/L", "assumed_standard"),
    ("chemistry", "bicarbonate"): unit("mEq/L", "assumed_standard"),
    ("chemistry", "bun"): unit("mg/dL", "assumed_standard"),
    ("chemistry", "calcium"): unit("mg/dL", "assumed_standard"),
    ("chemistry", "chloride"): unit("mEq/L", "assumed_standard"),
    ("chemistry", "creatinine"): unit("mg/dL", "assumed_standard"),
    ("chemistry", "glucose"): unit("mg/dL", "assumed_standard"),
    ("chemistry", "sodium"): unit("mEq/L", "assumed_standard"),
    ("chemistry", "potassium"): unit("mEq/L", "assumed_standard"),
    ("complete_blood_count", "hematocrit"): unit("%", "assumed_standard"),
    ("complete_blood_count", "hemoglobin"): unit("g/dL", "assumed_standard"),
    ("complete_blood_count", "mch"): unit("pg", "assumed_standard"),
    ("complete_blood_count", "mchc"): unit("g/dL", "assumed_standard"),
    ("complete_blood_count", "mcv"): unit("fL", "assumed_standard"),
    ("complete_blood_count", "platelet"): unit("K/uL", "assumed_standard"),
    ("complete_blood_count", "rbc"): unit("m/uL", "assumed_standard"),
    ("complete_blood_count", "rdw"): unit("%", "assumed_standard"),
    ("complete_blood_count", "rdwsd"): unit("fL", "assumed_standard"),
    ("complete_blood_count", "wbc"): unit("K/uL", "assumed_standard"),
    ("coagulation", "d_dimer"): unit(
        "ng/mL",
        "assumed_standard",
        "Raw units mix ng/mL FEU, ng/mL, and blank; using a generic ng/mL display unit.",
    ),
    ("coagulation", "fibrinogen"): unit("mg/dL", "assumed_standard"),
    ("coagulation", "thrombin"): unit("sec", "assumed_standard"),
    ("coagulation", "inr"): UNITLESS,
    ("coagulation", "pt"): unit("sec", "assumed_standard"),
    ("coagulation", "ptt"): unit("sec", "assumed_standard"),
    ("enzyme", "alt"): unit("IU/L", "assumed_standard"),
    ("enzyme", "alp"): unit("IU/L", "assumed_standard"),
    ("enzyme", "ast"): unit("IU/L", "assumed_standard"),
    ("enzyme", "amylase"): unit("IU/L", "assumed_standard"),
    ("enzyme", "bilirubin_total"): unit("mg/dL", "assumed_standard"),
    ("enzyme", "bilirubin_direct"): unit("mg/dL", "assumed_standard"),
    ("enzyme", "bilirubin_indirect"): unit("mg/dL", "assumed_standard"),
    ("enzyme", "ck_cpk"): unit("IU/L", "assumed_standard"),
    ("enzyme", "ck_mb"): unit("ng/mL", "raw_verified"),
    ("enzyme", "ggt"): unit("IU/L", "assumed_standard"),
    ("enzyme", "ld_ldh"): unit("IU/L", "assumed_standard"),
    ("inflammation", "crp"): unit("mg/L", "raw_verified"),
    ("cardiac_marker", "ck_mb"): unit("ng/mL", "raw_verified"),
    ("cardiac_marker", "ntprobnp"): unit("pg/mL", "assumed_standard"),
    ("cardiac_marker", "troponin_t"): unit("ng/mL", "raw_verified"),
    ("blood_differential", "wbc"): unit("K/uL", "assumed_standard"),
    ("blood_differential", "neutrophils_abs"): unit("K/uL", "assumed_standard"),
    ("blood_differential", "lymphocytes_abs"): unit("K/uL", "assumed_standard"),
    ("blood_differential", "monocytes_abs"): unit("K/uL", "assumed_standard"),
    ("blood_differential", "eosinophils_abs"): unit("K/uL", "assumed_standard"),
    ("blood_differential", "basophils_abs"): unit("K/uL", "assumed_standard"),
    ("blood_differential", "bands"): unit("%", "assumed_standard"),
    ("blood_differential", "immature_granulocytes"): unit("%", "assumed_standard"),
    ("blood_differential", "nrbc"): unit("%", "assumed_standard"),
    # Scores, stages, demographics-derived measurements
    ("gcs", "gcs"): UNITLESS,
    ("gcs", "gcs_motor"): UNITLESS,
    ("gcs", "gcs_verbal"): UNITLESS,
    ("gcs", "gcs_eyes"): UNITLESS,
    ("gcs", "gcs_unable"): CATEGORICAL,
    ("height", "height"): unit("cm", "sql_normalized", "MIMIC-Code converts inches to cm."),
    ("weight_durations", "weight"): unit("kg", "assumed_standard"),
    ("weight_durations", "weight_type"): CATEGORICAL,
    ("urine_output", "urineoutput"): unit("mL", "assumed_standard"),
    ("urine_output_rate", "uo"): unit("mL", "assumed_standard"),
    ("urine_output_rate", "urineoutput_6hr"): unit("mL", "assumed_standard"),
    ("urine_output_rate", "urineoutput_12hr"): unit("mL", "assumed_standard"),
    ("urine_output_rate", "urineoutput_24hr"): unit("mL", "assumed_standard"),
    ("urine_output_rate", "uo_mlkghr_6hr"): unit("mL/kg/hr", "assumed_standard"),
    ("urine_output_rate", "uo_mlkghr_12hr"): unit("mL/kg/hr", "assumed_standard"),
    ("urine_output_rate", "uo_mlkghr_24hr"): unit("mL/kg/hr", "assumed_standard"),
    ("urine_output_rate", "weight"): unit("kg", "assumed_standard"),
    ("kdigo_stages", "creat"): unit("mg/dL", "assumed_standard"),
    ("kdigo_stages", "creat_low_past_7day"): unit("mg/dL", "assumed_standard"),
    ("kdigo_stages", "creat_low_past_48hr"): unit("mg/dL", "assumed_standard"),
    ("kdigo_stages", "uo_rt_6hr"): unit("mL/kg/hr", "assumed_standard"),
    ("kdigo_stages", "uo_rt_12hr"): unit("mL/kg/hr", "assumed_standard"),
    ("kdigo_stages", "uo_rt_24hr"): unit("mL/kg/hr", "assumed_standard"),
    ("kdigo_stages", "aki_stage_creat"): UNITLESS,
    ("kdigo_stages", "aki_stage_uo"): UNITLESS,
    ("kdigo_stages", "aki_stage_crrt"): UNITLESS,
    ("kdigo_stages", "aki_stage"): UNITLESS,
    ("kdigo_stages", "aki_stage_smoothed"): UNITLESS,
    ("sofa", "sofa_24hours"): UNITLESS,
    ("sofa", "respiration_24hours"): UNITLESS,
    ("sofa", "coagulation_24hours"): UNITLESS,
    ("sofa", "liver_24hours"): UNITLESS,
    ("sofa", "cardiovascular_24hours"): UNITLESS,
    ("sofa", "cns_24hours"): UNITLESS,
    ("sofa", "renal_24hours"): UNITLESS,
    # Respiratory support and rhythm
    ("oxygen_delivery", "o2_flow"): unit("L/min", "assumed_standard"),
    ("oxygen_delivery", "o2_flow_additional"): unit("L/min", "assumed_standard"),
    ("oxygen_delivery", "o2_delivery_device_1"): CATEGORICAL,
    ("rhythm", "heart_rhythm"): CATEGORICAL,
    ("rhythm", "ectopy_type"): CATEGORICAL,
    ("rhythm", "ectopy_frequency"): CATEGORICAL,
    ("ventilation", "ventilation_status"): CATEGORICAL,
    ("ventilator_setting", "respiratory_rate_set"): unit("breaths/min", "assumed_standard"),
    ("ventilator_setting", "respiratory_rate_total"): unit("breaths/min", "assumed_standard"),
    ("ventilator_setting", "respiratory_rate_spontaneous"): unit("breaths/min", "assumed_standard"),
    ("ventilator_setting", "minute_volume"): unit("L/min", "assumed_standard"),
    ("ventilator_setting", "tidal_volume_set"): unit("mL", "assumed_standard"),
    ("ventilator_setting", "tidal_volume_observed"): unit("mL", "assumed_standard"),
    ("ventilator_setting", "tidal_volume_spontaneous"): unit("mL", "assumed_standard"),
    ("ventilator_setting", "plateau_pressure"): unit("cmH2O", "assumed_standard"),
    ("ventilator_setting", "peep"): unit("cmH2O", "assumed_standard"),
    ("ventilator_setting", "fio2"): unit(
        "%",
        "sql_normalized",
        "MIMIC-Code converts fraction-style FiO2 values to percent.",
    ),
    ("ventilator_setting", "flow_rate"): unit("L/min", "assumed_standard"),
    ("ventilator_setting", "ventilator_mode"): CATEGORICAL,
    ("ventilator_setting", "ventilator_mode_hamilton"): CATEGORICAL,
    ("ventilator_setting", "ventilator_type"): CATEGORICAL,
    # Actions/interventions
    ("vasoactive_agent", "dopamine"): unit("mcg/kg/min", "assumed_standard"),
    ("vasoactive_agent", "epinephrine"): unit("mcg/kg/min", "assumed_standard"),
    ("vasoactive_agent", "norepinephrine"): unit(
        "mcg/kg/min",
        "sql_normalized",
        "MIMIC-Code converts mg/kg/min norepinephrine rates to mcg/kg/min.",
    ),
    ("vasoactive_agent", "phenylephrine"): unit(
        "mcg/kg/min",
        "sql_normalized",
        "MIMIC-Code weight-normalizes mcg/min phenylephrine rates when patient weight is available.",
    ),
    ("vasoactive_agent", "vasopressin"): unit(
        "units/hour",
        "sql_normalized",
        "MIMIC-Code converts units/min vasopressin rates to units/hour.",
    ),
    ("vasoactive_agent", "dobutamine"): unit("mcg/kg/min", "assumed_standard"),
    ("vasoactive_agent", "milrinone"): unit("mcg/kg/min", "assumed_standard"),
    ("norepinephrine_equivalent_dose", "norepinephrine_equivalent_dose"): unit(
        "mcg/kg/min",
        "assumed_standard",
    ),
    ("antibiotic", "antibiotic"): CATEGORICAL,
    ("antibiotic", "route"): CATEGORICAL,
    ("rrt", "dialysis_present"): UNITLESS,
    ("rrt", "dialysis_active"): UNITLESS,
    ("rrt", "dialysis_type"): CATEGORICAL,
    ("invasive_line", "line_type"): CATEGORICAL,
    ("invasive_line", "line_site"): CATEGORICAL,
    ("neuroblock", "drug_rate"): unit(
        "mg/kg/hour",
        "assumed_standard",
        "Dominant raw rate unit is mg/kg/hour; rare rows use mg/hour, mcg/kg/min, or blank.",
    ),
    ("neuroblock", "drug_amount"): unit(
        "mg",
        "assumed_standard",
        "Dominant raw amount unit is mg; rare rows use mcg.",
    ),
    # CRRT contains several machine settings whose display units come from raw units or d_items labels.
    ("crrt", "crrt_mode"): CATEGORICAL,
    ("crrt", "access_pressure"): unit("mmHg", "assumed_standard"),
    ("crrt", "blood_flow"): unit("mL/min", "assumed_standard"),
    ("crrt", "citrate"): unit("mL/hr", "raw_verified"),
    ("crrt", "current_goal"): unit("mL", "raw_verified"),
    ("crrt", "dialysate_fluid"): CATEGORICAL,
    ("crrt", "dialysate_rate"): unit("mL/hr", "assumed_standard"),
    ("crrt", "effluent_pressure"): unit("mmHg", "assumed_standard"),
    ("crrt", "filter_pressure"): unit("mmHg", "assumed_standard"),
    ("crrt", "heparin_concentration"): unit(
        "units/mL",
        "assumed_standard",
        "Raw valueuom is blank, but d_items labels this as Heparin Concentration (units/mL).",
    ),
    ("crrt", "heparin_dose"): unit(
        "units/hour",
        "assumed_standard",
        "Raw valueuom is units, and d_items labels this as Heparin Dose (per hour).",
    ),
    ("crrt", "hourly_patient_fluid_removal"): unit("mL", "assumed_standard"),
    ("crrt", "prefilter_replacement_rate"): unit("mL/hr", "assumed_standard"),
    ("crrt", "postfilter_replacement_rate"): unit("mL/hr", "assumed_standard"),
    ("crrt", "replacement_fluid"): CATEGORICAL,
    ("crrt", "replacement_rate"): unit("mL/hr", "assumed_standard"),
    ("crrt", "return_pressure"): unit("mmHg", "assumed_standard"),
    ("crrt", "ultrafiltrate_output"): unit("mL", "assumed_standard"),
    ("crrt", "system_active"): UNITLESS,
    ("crrt", "clots"): UNITLESS,
    ("crrt", "clots_increasing"): UNITLESS,
    ("crrt", "clotted"): UNITLESS,
}


def lookup_unit(table: str, variable: str) -> UnitSpec:
    """Return a conservative unit spec for a derived table column."""

    return CANONICAL_UNITS.get((table, variable), NEEDS_REVIEW)
